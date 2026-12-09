"""Reach direction helpers and OutOfReach / NoWayOver exceptions.

All kinematic reachability evaluation now lives in rammp_feeding.align (URDF-derived vectorized FeedingReachMap).
This module keeps only the shared plain-English driving direction formatter (used by both feeding and drinking)
and the OutOfReach / NoWayOver exception hierarchy.
"""

from __future__ import annotations

import math

from rammp_feeding import scene
from rammp_feeding.arm import MoveError
from rammp_feeding.config import cfg

ROUND_M = 0.05                      # distances rounded to nearest 5 cm
LITTLE_M = 0.04                     # under this -> "a little"
AXIS_SWITCH_M = 0.03                # keep previous axis unless the other is this much larger
NO_ZONE = "The arm cannot reach the bowl from here"
MOVE_A_LITTLE = "Move the chair a little nearer the bowl"


def planner_margin_deg() -> float:
    """planner.joint_limit_margin_rad in degrees (RAMMP-CuRobo's GOAL_IN_LIMIT_MARGIN)."""
    return math.degrees(float(cfg.get("planner.joint_limit_margin_rad", 0.1) or 0.0))


def on() -> bool:
    """reach.use: pre-start alignment and reachability guidance (default on)."""
    return bool(cfg.get("reach.use", True))


def instruction(to_zone, axis=None):
    """User driving direction bringing an object `to_zone` (dx, dy in arm_mount frame) into reach -> (word, m, axis).
    dx < 0 (zone closer than object) -> "closer"; dx > 0 -> "back";
    dy < 0 (zone to object's right) -> "left"; dy > 0 -> "right"."""
    dx, dy = float(to_zone[0]), float(to_zone[1])
    ax, ay = abs(dx), abs(dy)
    if axis == "x":
        pick = "y" if ay > ax + AXIS_SWITCH_M else "x"
    elif axis == "y":
        pick = "x" if ax > ay + AXIS_SWITCH_M else "y"
    else:
        pick = "x" if ax >= ay else "y"
    if pick == "x":
        return ("closer" if dx < 0 else "back"), ax, "x"
    return ("left" if dy < 0 else "right"), ay, "y"


def words(word, metres):
    """Plain-English driving guidance: 'Move closer, about 15 cm' or 'Move left a little'."""
    if metres < LITTLE_M:
        return "Move %s a little" % word
    return "Move %s, about %d cm" % (word, int(round(max(metres, ROUND_M) / ROUND_M) * ROUND_M * 100))


class OutOfReach(MoveError):
    """Bowl out of reach; `told` carries the plain-English chair-move guidance."""

    def __init__(self, why: str, told: str):
        super().__init__(why)
        self.told = told


class NoWayOver(OutOfReach):
    """Move over the bowl refused; `told` carries plain-English chair-move guidance from align.FeedingReachMap."""


def no_way_over(arm, e: Exception) -> NoWayOver:
    """Build NoWayOver with plain-English direction from the cached URDF FeedingReachMap."""
    told = MOVE_A_LITTLE
    if on():
        try:
            from rammp_feeding import align
            rmap = align.get_reach_map(arm)
            xy = scene.workspace().get("bowl_xy")
            if rmap is not None and xy is not None:
                msg, _, _ = rmap.direction_for(xy)
                if msg and "Ready" not in msg:
                    told = msg
        except Exception:  # noqa: BLE001
            pass
    return NoWayOver("the move over the bowl refused (%s)" % e, told)
