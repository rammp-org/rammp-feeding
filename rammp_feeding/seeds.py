"""Teacher IK seed bank exported from parallel digital-twin simulations (teacher_seeds.json).

Provides fast k-nearest-neighbor joint seed lookups (in degrees, matching rammp_feeding / Kinova Gen3)
for bowl acquisition, fork holder pick, and drink cup grasp around the finalized 3-item table layout.
Automatically converts world-frame XY entries into arm_mount frame when arm_mount_world_m is recorded.
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from rammp_feeding.config import cfg, state_dir

log = logging.getLogger("rammp")

_CACHE: dict[str, tuple[float, dict]] = {}


def _seed_path(path: str | Path | None = None) -> Path | None:
    if path is not None:
        p = Path(path).expanduser()
        return p if p.exists() else None
    configured = cfg.get("planner.teacher_seeds_file", None)
    if configured:
        p = Path(str(configured)).expanduser()
        if p.exists():
            return p
    default_p = state_dir() / "teacher_seeds.json"
    return default_p if default_p.exists() else None


def load_bank(path: str | Path | None = None) -> dict | None:
    """Load and mtime-cache teacher_seeds.json; returns None if not present."""
    p = _seed_path(path)
    if p is None:
        return None
    key = str(p.resolve())
    mtime = p.stat().st_mtime
    cached = _CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    try:
        bank = json.loads(p.read_text())
    except Exception as e:  # noqa: BLE001
        log.warning("  teacher_seeds.json unreadable (%s): %s", p, e)
        return None
    _CACHE[key] = (mtime, bank)
    return bank


def _origin_xy(bank: dict) -> np.ndarray:
    frame = str(bank.get("frame", "")).lower()
    if frame.startswith("world") and bank.get("arm_mount_world_m") is not None:
        am = bank["arm_mount_world_m"]
        return np.array([float(am[0]), float(am[1])], float)
    return np.zeros(2, float)


def nearest_seeds(
    category: str,
    phase: str,
    xy_base: Sequence[float],
    *,
    yaw_deg: float | None = None,
    k: int = 5,
    max_dist_m: float = 0.35,
    path: str | Path | None = None,
) -> list[list[float]]:
    """Return up to k nearest teacher joint seeds (deg, 7-DOF) for (category, phase) near xy_base.

    category: 'feeding_bowl_seeds' | 'fjork_holder_seeds' | 'drink_cup_seeds'
    phase:    e.g. 'bowl_over', 'bowl_stab', 'post_acquire', 'fjork_hover', 'fjork_insert', 'cup_top_groove'
    xy_base:  [x, y] in arm_mount (base) frame, metres.
    """
    bank = load_bank(path)
    if not bank:
        return []
    entries = bank.get(category) or []
    if not entries:
        return []
    origin = _origin_xy(bank)
    tx, ty = float(xy_base[0]), float(xy_base[1])
    scored: list[tuple[float, float, list[float]]] = []
    for e in entries:
        seeds = e.get("seeds") or {}
        q = seeds.get(phase)
        if q is None or len(q) != 7:
            continue
        ex, ey = float(e["xy"][0]) - origin[0], float(e["xy"][1]) - origin[1]
        dist_m = math.hypot(ex - tx, ey - ty)
        if dist_m > max_dist_m:
            continue
        cost = (dist_m / 0.05) ** 2
        if yaw_deg is not None and e.get("yaw_deg") is not None:
            if category == "fjork_holder_seeds":
                dyaw = ((float(e["yaw_deg"]) - float(yaw_deg) + 90.0) % 180.0) - 90.0
            else:
                dyaw = ((float(e["yaw_deg"]) - float(yaw_deg) + 180.0) % 360.0) - 180.0
            cost += (dyaw / 30.0) ** 2
        margin = float(e.get("margin_deg", 0.0))
        scored.append((cost, -margin, [float(v) for v in q]))
    scored.sort(key=lambda t: (t[0], t[1]))
    # Deduplicate seeds within 3 deg max-norm so IK tries genuinely distinct teacher shapes
    out: list[list[float]] = []
    for _, _, q in scored:
        if all(max(abs((a - b + 180.0) % 360.0 - 180.0) for a, b in zip(q, prev)) > 3.0 for prev in out):
            out.append(q)
            if len(out) >= k:
                break
    return out
