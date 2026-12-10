"""Where a task works, from its success data: a data format, a region model, and the chair's
target and per-axis slack, so a line-up guide asks only for the precision the data needs.

The data (PlacementData, one JSON file per appliance and arm-mount height) is object-relative:
each sample is where the appliance's reference point and heading were, seen from the chair, and
how often the task worked there. The convention is the kitchen placement grids' (2026-12-09):

    (x, y)  the closed door's handle-bar FRONT at mid-bar height, in arm_mount (m; +x ahead of
            the arm, +y to its left)
    yaw     the door's INWARD heading in arm_mount (deg, from +x toward +y; 0 = square)

so the same file serves any kitchen: wherever the appliance stands, the chair must see it at one
of these placements. Samples carry their source ("sim_plan": offline cuRobo planning, "robot": a
run on the arm) and attempts / successes, so robot runs add to a sim grid later (add_runs).

The region (PlacementRegion) is the cells where every requested task worked (the intersection),
each sample standing for its grid cell (+- half a step). Then, per axis margins (Margin: the
measurement's noise and drift, default 1.5 cm and 1.5 deg, as the microwave line-up re-takes the
face):

    good zone   the feasible set eroded by the margin: a point is in when every point within the
                margin of it is feasible, so "in" means robust, not on a knife edge
    robust      the most robust cell: the deepest inside the feasible set (Chebyshev, in grid
                steps), the default target
    target      the nearest point of the zone (eroded a bit deeper, so arriving is clearly in)
                from where the chair is now, by the chair's own moves (forward / back, turn on
                the spot, sideways; sideways costs double: a chair can't step sideways)
    slack       per axis of the chair's moves, how far it can go from a point and stay in the
                zone: the words and the picture ask only for that precision
    inside      with hysteresis: in once inside the zone eroded by the margin, out only once
                outside the zone eroded by (1 - hysteresis) x the margin
    empty       when no cell passes every task: which task excludes it (excluded_by) and the
                best partial set (partial()), never a made-up target

RegionSpot binds a region to the chair (arm_mount in base_link, the footprint) and to a
parking.Face, and is what parking.ParkModel(region=...) takes in place of a Spot: each update
it gives the goal (base_link in W), the tolerance the words use, and whether the chair is in.

Pure numpy, no ROS. Each data file says what it is: the grids are planning only (no grip,
contact, door dynamics or perception error).
"""

from __future__ import annotations

import collections
import glob
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .parking import CHAIR, Face, Footprint, Offset, ParkBox, Pose2D, Tolerance, offset

FORMAT = "ramms-placement/1"
SIM, ROBOT = "sim_plan", "robot"
SOURCES = (SIM, ROBOT)
COLUMNS = ("x", "y", "yaw", "attempts", "successes")

FRAME = {
    "chair": "arm_mount (the arm's base on the chair); +x ahead of the arm, +y to its left, z up",
    "x_y": "m: the closed door's handle-bar front, at mid-bar height, in arm_mount",
    "yaw": "deg: the door's inward heading (into the appliance) in arm_mount, from +x toward +y; "
    "0 = the door square to the chair",
    "cell": "each sample stands for its grid cell: +- half a step on every axis",
}

# The kitchen placement grids' tasks and the variants REPORT.md counts (its combine.py --require
# line): the fridge close holding a container, the shelf grab from the look-at with the fingers at
# the grip, the button press on Start 30s judged without the twin's estimated side wall.
APP_TASKS = {
    "fridge": ("fridge_open", "fridge_close", "fridge_peer", "fridge_grab"),
    "microwave": ("mw_open", "mw_close", "mw_grab", "mw_place", "mw_button"),
}
REPORT_REQUIRE = (
    "fridge_close[hold=1]",
    "fridge_grab[item=shelf,start=lookat,variant=fingers_at_grip]",
    "mw_button[button=start_30s]",
)
VARIANT_FIELDS = ("item", "start", "button", "hold", "variant")
ALT_OK = {"mw_button": "ok_no_wall"}  # combine.py: the press hits the twin's estimated wall
TASK_LABELS = {
    "fridge_open": "open the door",
    "fridge_close": "close the door",
    "fridge_peer": "look inside",
    "fridge_grab": "grab from the shelf",
    "mw_open": "open the door",
    "mw_close": "close the door",
    "mw_grab": "take out",
    "mw_place": "put in",
    "mw_button": "press Start",
}

# ================================================================ SE(2), vectorised (yaw in rad)


def _wrap(a):
    return (np.asarray(a, float) + np.pi) % (2.0 * np.pi) - np.pi


def _compose(a, b) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    return np.stack(
        [
            a[..., 0] + c * b[..., 0] - s * b[..., 1],
            a[..., 1] + s * b[..., 0] + c * b[..., 1],
            _wrap(a[..., 2] + b[..., 2]),
        ],
        -1,
    )


def _inverse(a) -> np.ndarray:
    a = np.asarray(a, float)
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    x, y = a[..., 0], a[..., 1]
    return np.stack([-(c * x + s * y), s * x - c * y, _wrap(-a[..., 2])], -1)


def _arr(p: Pose2D) -> np.ndarray:
    return np.array([p.x, p.y, p.yaw], float)


def _pose(a) -> Pose2D:
    return Pose2D(float(a[0]), float(a[1]), float(a[2]))


def _rad(q) -> np.ndarray:
    """Placements (x, y, yaw deg) as SE(2) arrays (yaw rad)."""
    q = np.array(q, float)
    q[..., 2] = np.radians(q[..., 2])
    return q


def _deg(a) -> np.ndarray:
    a = np.array(a, float)
    a[..., 2] = np.degrees(a[..., 2])
    return a


# ================================================================ the data


@dataclass(frozen=True)
class Axis:
    """A grid axis: `n` cell centres from `start`, `step` apart (m, or deg for yaw)."""

    start: float
    step: float
    n: int

    @property
    def values(self) -> np.ndarray:
        return self.start + self.step * np.arange(self.n)

    @property
    def lo(self) -> float:
        return self.start - self.step / 2.0

    @property
    def hi(self) -> float:
        return self.start + (self.n - 0.5) * self.step

    def index(self, v) -> np.ndarray:
        """The cell containing v (may be out of range: < 0 or >= n)."""
        return np.floor((np.asarray(v, float) - self.start) / self.step + 0.5 + 1e-9).astype(int)

    def to_dict(self) -> dict:
        end = self.start + self.step * (self.n - 1)
        return {"from": round(self.start, 4), "to": round(end, 4), "step": round(self.step, 4)}

    @staticmethod
    def from_dict(d) -> Axis:
        start, step = float(d["from"]), float(d["step"])
        return Axis(start, step, int(round((float(d["to"]) - start) / step)) + 1)

    @staticmethod
    def fit(values) -> Axis:
        """The lattice through these values (they must lie on one)."""
        v = np.unique(np.round(np.asarray(values, float), 4))
        if len(v) == 1:
            return Axis(float(v[0]), 1.0, 1)
        step = float(np.round(np.min(np.diff(v)), 4))
        ax = Axis(float(v[0]), step, int(round((v[-1] - v[0]) / step)) + 1)
        if np.max(np.abs(ax.values[ax.index(v)] - v)) > 1e-3:
            raise ValueError(f"values off a {step} lattice: {v}")
        return ax


@dataclass(frozen=True)
class TaskInfo:
    """What a task's samples are: its `label` (words for the user: "close the door"), the
    `variant` they are of ({} for any, merged), the code versions tested, a note, and the top
    refusals (stage, count) among its failures."""

    label: str = ""
    variant: dict = field(default_factory=dict)
    code: tuple = ()
    note: str = ""
    refusals: tuple = ()

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "variant": dict(self.variant),
            "code": list(self.code),
            "note": self.note,
            "refusals": [list(r) for r in self.refusals],
        }

    @staticmethod
    def from_dict(d) -> TaskInfo:
        return TaskInfo(
            d.get("label", ""),
            dict(d.get("variant", {})),
            tuple(d.get("code", ())),
            d.get("note", ""),
            tuple(tuple(r) for r in d.get("refusals", ())),
        )


@dataclass
class PlacementData:
    """Where an appliance's tasks worked, object-relative (module docstring, FRAME). `samples`
    maps (task, source) to rows (x, y, yaw deg, attempts, successes); rows off the grid's
    centres are snapped to their cell, rows outside the grid are ignored by the region."""

    appliance: str
    mount_m: float
    x: Axis
    y: Axis
    yaw: Axis
    tasks: dict[str, TaskInfo]
    samples: dict[tuple[str, str], np.ndarray]
    meta: dict = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.x.n, self.y.n, self.yaw.n)

    def axes(self) -> tuple[Axis, Axis, Axis]:
        return (self.x, self.y, self.yaw)

    def counts(self, task: str, source: str) -> tuple[np.ndarray, np.ndarray]:
        """(attempts, successes) per cell (int grids) of `task` from `source`."""
        att = np.zeros(self.shape, int)
        suc = np.zeros(self.shape, int)
        rows = self.samples.get((task, source))
        if rows is None or len(rows) == 0:
            return att, suc
        idx = np.stack([ax.index(rows[:, k]) for k, ax in enumerate(self.axes())], -1)
        keep = np.all((idx >= 0) & (idx < np.array(self.shape)), axis=1)
        i = tuple(idx[keep].T)
        np.add.at(att, i, rows[keep, 3].astype(int))
        np.add.at(suc, i, rows[keep, 4].astype(int))
        return att, suc

    def outcome(self, task: str, *, robot_min_rate: float = 0.5) -> np.ndarray:
        """Per cell: 1 the task works, 0 it doesn't, -1 unknown (never tried). Robot runs, where
        there are any, decide: works when successes / attempts >= robot_min_rate. Elsewhere the
        sim: works when any attempt planned (a rerun that planned counts, as combine.py)."""
        out = np.full(self.shape, -1, np.int8)
        sa, ss = self.counts(task, SIM)
        out[sa > 0] = (ss[sa > 0] > 0).astype(np.int8)
        ra, rs = self.counts(task, ROBOT)
        m = ra > 0
        out[m] = (rs[m] >= robot_min_rate * ra[m]).astype(np.int8)
        return out

    def add_runs(self, task: str, source: str, rows) -> None:
        """Add samples (rows of x, y, yaw deg, attempts, successes) of `task` from `source`."""
        if source not in SOURCES:
            raise ValueError(f"source {source!r}: one of {SOURCES}")
        if task not in self.tasks:
            self.tasks[task] = TaskInfo(TASK_LABELS.get(task, task))
        new = np.asarray(rows, float).reshape(-1, 5)
        old = self.samples.get((task, source))
        self.samples[(task, source)] = new if old is None else np.vstack([old, new])

    # ------------------------------------------------------------ files

    def to_dict(self) -> dict:
        def row(r):
            x, y, yaw, a, s = r
            yaw = round(float(yaw), 1)
            yv = int(yaw) if yaw.is_integer() else yaw
            return [round(float(x), 4), round(float(y), 4), yv, int(a), int(s)]

        return {
            "format": FORMAT,
            "appliance": self.appliance,
            "mount_m": self.mount_m,
            "frame": FRAME,
            "grid": {"x": self.x.to_dict(), "y": self.y.to_dict(), "yaw": self.yaw.to_dict()},
            "meta": self.meta,
            "tasks": {k: v.to_dict() for k, v in self.tasks.items()},
            "samples": [
                {"task": t, "source": s, "columns": list(COLUMNS), "rows": [row(r) for r in rows]}
                for (t, s), rows in self.samples.items()
            ],
        }

    @staticmethod
    def from_dict(d) -> PlacementData:
        if d.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} file: {d.get('format')!r}")
        g = d["grid"]
        samples = {}
        for s in d["samples"]:
            if list(s.get("columns", COLUMNS)) != list(COLUMNS):
                raise ValueError(f"columns {s['columns']}: expected {COLUMNS}")
            samples[(s["task"], s["source"])] = np.asarray(s["rows"], float).reshape(-1, 5)
        return PlacementData(
            d["appliance"],
            float(d["mount_m"]),
            Axis.from_dict(g["x"]),
            Axis.from_dict(g["y"]),
            Axis.from_dict(g["yaw"]),
            {k: TaskInfo.from_dict(v) for k, v in d["tasks"].items()},
            samples,
            dict(d.get("meta", {})),
        )

    def to_json(self) -> str:
        """JSON with one sample row per line (readable diffs when robot runs are added)."""
        d = self.to_dict()
        samples = d.pop("samples")
        head = json.dumps(d, indent=1)
        parts = []
        for s in samples:
            rows = ",\n".join("  " + json.dumps(r, separators=(",", ":")) for r in s["rows"])
            parts.append(
                f' {{"task": {json.dumps(s["task"])}, "source": {json.dumps(s["source"])}, '
                f'"columns": {json.dumps(s["columns"])}, "rows": [\n{rows}\n ]}}'
            )
        return head[:-2] + ',\n "samples": [\n' + ",\n".join(parts) + "\n ]\n}\n"

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())
        return path

    @staticmethod
    def load(path) -> PlacementData:
        return PlacementData.from_dict(json.loads(Path(path).read_text()))


def load_placement(path) -> PlacementData:
    """A placement data file (PlacementData.load)."""
    return PlacementData.load(path)


# ------------------------------------------------------------ the kitchen placement grids


def _variant(r) -> str:
    v = [f"{f}={r[f]}" for f in VARIANT_FIELDS if f in r and r[f] is not None]
    return r["task"] + (f"[{','.join(v)}]" if v else "")


def _parse_require(req: str) -> tuple[str, dict]:
    if "[" not in req:
        return req, {}
    task, rest = req.split("[", 1)
    return task, dict(kv.split("=", 1) for kv in rest.rstrip("]").split(","))


def convert_grid_results(
    results_dir,
    appliance: str,
    *,
    mount: float = 0.502,
    require=REPORT_REQUIRE,
    alt_ok=ALT_OK,
    note: str = "",
) -> PlacementData:
    """The kitchen placement grids' `results/<task>.jsonl` (one record per placement: x, y,
    yaw, mount, ok, stage, variants) as PlacementData, sim_plan samples. Each task keeps the
    variant `require` names for it (exactly, as combine.py --require), or every variant merged
    (a cell works when any did, as combine.py) when none is named; mw_button's ok is its
    ok_no_wall (alt_ok). Records at another mount are skipped."""
    reqs = {}
    for q in require:
        task, kv = _parse_require(q)
        reqs[task] = (q, kv)
    agg = collections.defaultdict(lambda: [0, 0])  # (task, key) -> attempts, successes
    codes = collections.defaultdict(set)
    why = collections.defaultdict(collections.Counter)
    for f in sorted(glob.glob(os.path.join(str(results_dir), "*.jsonl"))):
        with open(f) as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                task = r["task"]
                if r.get("app") != appliance or task not in APP_TASKS[appliance]:
                    continue
                if abs(float(r.get("mount", mount)) - mount) > 1e-3:
                    continue
                if task in reqs and _variant(r) != reqs[task][0]:
                    continue
                ok = bool(r.get(alt_ok[task], r["ok"])) if task in alt_ok else bool(r["ok"])
                key = (task, round(float(r["x"]), 3), round(float(r["y"]), 3))
                key += (round(float(r.get("yaw", 0.0)), 1),)
                a = agg[key]
                a[0] += 1
                a[1] += int(ok)
                if r.get("code"):
                    codes[task].add(str(r["code"]))
                if not ok:
                    why[task][r.get("stage") or "?"] += 1
    if not agg:
        raise ValueError(f"no {appliance} records at mount {mount} in {results_dir}")
    keys = np.array([k[1:] for k in agg], float)
    x, y, yaw = (Axis.fit(keys[:, i]) for i in range(3))
    tasks = {}
    samples = {}
    for task in APP_TASKS[appliance]:
        rows = [[*k[1:], *agg[k]] for k in sorted(agg) if k[0] == task]
        if not rows:
            continue
        tasks[task] = TaskInfo(
            TASK_LABELS.get(task, task),
            dict(reqs.get(task, (None, {}))[1]),
            tuple(sorted(codes[task])),
            "ok = ok_no_wall (the twin's estimated side wall excluded)" if task in alt_ok else "",
            tuple(why[task].most_common(3)),
        )
        samples[(task, SIM)] = np.asarray(rows, float)
    meta = {
        "source": "kitchen placement grids, offline planning (cuRobo, gen_1_5 config, a fake "
        "arm that jumps to each move's end, the demo twin as perfect perception)",
        "not_modelled": "grip, contact force, door dynamics, real perception error",
        "results": "/".join(Path(results_dir).resolve().parts[-2:]),
        "require": list(require),
        "converter": "ramms_ui_tools.placement.convert_grid_results",
    }
    if note:
        meta["note"] = note
    return PlacementData(appliance, float(mount), x, y, yaw, tasks, samples, meta)


def placement_from_front(handle, normal) -> tuple[float, float, float]:
    """A measured front (the handle in arm_mount and the door's normal, either way round) as a
    placement (x, y, yaw deg): the microwave's placement.py records (`handle_in_base`,
    `normal_in_base`) and line_up.Front. The detector's handle point is taken as the bar front."""
    h = np.asarray(handle, float)
    n = np.asarray(normal, float)[:2]
    if float(n @ h[:2]) < 0:  # pointing out of the door, toward the arm: make it inward
        n = -n
    return float(h[0]), float(h[1]), math.degrees(math.atan2(n[1], n[0]))


def robot_rows(records, task: str) -> np.ndarray:
    """Rows (x, y, yaw, 1, ok) of `task` from robot run records: dicts with `task`, `ok`, and
    either `handle_in_base` + `normal_in_base` (the microwave's placements.jsonl) or x, y, yaw.
    Task names are matched as given or with the appliance's prefix ("open" -> "mw_open")."""
    out = []
    for r in records:
        name = r.get("task", "")
        if name != task and not task.endswith("_" + name):
            continue
        if "handle_in_base" in r:
            x, y, yaw = placement_from_front(r["handle_in_base"], r["normal_in_base"])
        else:
            x, y, yaw = float(r["x"]), float(r["y"]), float(r.get("yaw", 0.0))
        out.append([x, y, yaw, 1, int(bool(r["ok"]))])
    return np.asarray(out, float).reshape(-1, 5)


# ================================================================ the region


@dataclass(frozen=True)
class Margin:
    """How far a measurement may be off (noise and drift), per data axis: x, y m, yaw deg."""

    x: float = 0.015
    y: float = 0.015
    yaw: float = 1.5

    def scaled(self, k: float) -> Margin:
        return Margin(self.x * k, self.y * k, self.yaw * k)

    def array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.yaw], float)


# gen_1_5's footprint in base_link, a stand-in: parking.CHAIR (which puts base_link 0.49 m
# behind the drive axle, as on flatbot) moved 0.49 m back. rammp-deployments
# gen_1_5/transforms/world.yaml (2026-12-08 fit): "on gen_1_5 base_link is likely at the drive
# axle". With CHAIR the footrests would reach 1.10 m ahead of base_link: past the fridge's handle
# (0.92 m) at the data's own target. Measure the real chair.
GEN15_FOOTPRINT = Footprint(back=CHAIR.back - 0.49, front=CHAIR.front - 0.49)


@dataclass(frozen=True)
class ChairMount:
    """The chair as the region sees it: arm_mount in base_link (on the floor) and the footprint
    (whose centre is where the chair turns). Default gen_1_5's: arm_mount from TF (world.yaml,
    2026-12-09) and GEN15_FOOTPRINT, centred on the drive axle."""

    mount: Pose2D = Pose2D(0.0775, 0.344, 0.0)
    footprint: Footprint = GEN15_FOOTPRINT


GEN15 = ChairMount()  # gen_1_5's arm_mount and footprint
TURNED = Pose2D(0.0, 0.0, math.pi)  # a Face's centre, facing into the appliance


@dataclass(frozen=True)
class Slack:
    """How far the chair can move from a point, one axis at a time, and stay in the zone:
    (back, forward) along its heading m (`ahead`: lo <= 0 <= hi), (right, left) sideways m
    (`left`), (right, left) turning on the spot deg (`yaw`). `cap`: the sweep's reach (m, deg):
    a value at it means "at least". Empty (0, 0) when the point is outside."""

    ahead: tuple[float, float] = (0.0, 0.0)
    left: tuple[float, float] = (0.0, 0.0)
    yaw: tuple[float, float] = (0.0, 0.0)
    cap: tuple[float, float] = (0.30, 30.0)

    def tolerance(self, floor=(0.01, 0.01, 1.0)) -> Tolerance:
        """A symmetric parking.Tolerance (the nearer side of each axis, at least `floor`)."""
        a = max(floor[0], min(-self.ahead[0], self.ahead[1]))
        s = max(floor[1], min(-self.left[0], self.left[1]))
        w = max(floor[2], min(-self.yaw[0], self.yaw[1]))
        return Tolerance(along=a, across=s, yaw_deg=w)


def grown_box(footprint: Footprint, slack: Slack, *, turns: int = 9) -> Footprint:
    """The box a chair parks inside (in base_link at the target): `footprint` grown by `slack`.
    Each edge moves out by the larger of
      - the slack's own move toward that side: back / forward (`ahead`), right / left (`left`),
        so the chair driven or shifted alone to the box's edge is still in the zone;
      - the footprint's corners swept as the chair turns on the spot (about the footprint's
        centre) through the yaw slack, so the chair turned alone as far as the data allows still
        fits.
    The box stays square to the target's heading. Moves combined (shifted AND turned) can fit
    the box and be outside the zone: the region, not the box, says when the chair is in."""
    cx, cy = footprint.centre
    C = footprint.corners() - (cx, cy)
    pts = [C]
    for a in np.radians(np.linspace(slack.yaw[0], slack.yaw[1], turns)):
        c, s = math.cos(a), math.sin(a)
        pts.append(C @ np.array([[c, s], [-s, c]]))
    P = np.vstack(pts) + (cx, cy)
    return Footprint(
        back=min(footprint.back + slack.ahead[0], float(P[:, 0].min())),
        front=max(footprint.front + slack.ahead[1], float(P[:, 0].max())),
        right=min(footprint.right + slack.left[0], float(P[:, 1].min())),
        left=max(footprint.left + slack.left[1], float(P[:, 1].max())),
    )


@dataclass(frozen=True)
class Explanation:
    """Why a set of tasks has no zone: `excluded_by` (the tasks that work nowhere the others
    do), `nowhere` (those that work in no cell at all), and the best partial set."""

    tasks: tuple
    excluded_by: tuple
    nowhere: tuple
    partial: tuple
    partial_cells: int
    labels: dict

    def short(self) -> str:
        """For the feed: a state, a few words ("No spot to close the door")."""
        t = self.excluded_by[0] if self.excluded_by else ""
        return f"No spot to {self.labels.get(t, t)}" if t else "No spot for these tasks"

    def sentence(self, appliance: str = "") -> str:
        """For the panel: what excludes it and what is offered instead."""
        what = " and ".join(self.labels.get(t, t) for t in self.excluded_by) or "do every task"
        thing = f"the {appliance}" if appliance else "here"
        where = "anywhere" if self.nowhere else "from where the other tasks work"
        s = f"The arm can't {what} {where} in front of {thing} in the planning data."
        if self.partial:
            rest = ", ".join(self.labels.get(t, t) for t in self.partial)
            s += f" You can line up for the rest: {rest}."
        return s


class PlacementRegion:
    """Where every task in `tasks` (default all) works, from `data` (module docstring).

    margin       noise and drift per axis (Margin): the zone is the feasible set eroded by it
    hysteresis   in at the margin, out at (1 - hysteresis) x it; the target is aimed at
                 (1 + hysteresis) x it, so arriving is clearly in
    chair        ChairMount: how the chair's moves change the placement (slack, target)
    weights      the cost of 1 cm forward or back, 1 cm sideways, 1 deg turned (nearest target)
    resolution   the lattice (m, m, deg) the target is searched on

    Pure, stateless; RegionSpot holds the hysteresis and the last target."""

    def __init__(
        self,
        data: PlacementData,
        tasks=None,
        *,
        margin: Margin = Margin(),
        hysteresis: float = 0.5,
        chair: ChairMount = GEN15,
        robot_min_rate: float = 0.5,
        weights=(1.0, 2.0, 1.0),
        resolution=(0.01, 0.01, 1.0),
    ):
        self.data = data
        self.tasks = tuple(tasks) if tasks else tuple(data.tasks)
        missing = [t for t in self.tasks if t not in data.tasks]
        if missing:
            raise KeyError(f"no data for {missing} (have {list(data.tasks)})")
        self.margin, self.hysteresis = margin, float(hysteresis)
        self.chair = chair
        self.robot_min_rate = float(robot_min_rate)
        self.weights = np.array(weights, float)
        self.resolution = np.array(resolution, float)
        self.outcomes = {t: data.outcome(t, robot_min_rate=robot_min_rate) for t in self.tasks}
        st = np.stack([self.outcomes[t] for t in self.tasks])
        self.feasible = np.all(st == 1, axis=0)
        # as combine.py: no task failed, some never ran, some worked
        self.unknown = np.all(st != 0, axis=0) & np.any(st == -1, axis=0) & np.any(st == 1, axis=0)
        bad = np.pad((~self.feasible).astype(np.int64), 1, constant_values=1)
        self._sat = np.zeros(tuple(s + 1 for s in bad.shape), np.int64)
        self._sat[1:, 1:, 1:] = bad.cumsum(0).cumsum(1).cumsum(2)
        self._depth = _chebyshev_depth(self.feasible)
        self._cands = None

    # ------------------------------------------------------------ the sets

    @property
    def empty(self) -> bool:
        return not bool(self.feasible.any())

    @property
    def cells(self) -> int:
        return int(self.feasible.sum())

    def centres(self, mask=None) -> np.ndarray:
        """Cell centres (N x 3: x, y, yaw deg) where `mask` (default feasible) is set."""
        m = self.feasible if mask is None else mask
        i = np.argwhere(m)
        return np.column_stack([ax.values[i[:, k]] for k, ax in enumerate(self.data.axes())])

    def good(self, q, margin: Margin | None = None) -> np.ndarray:
        """Whether each placement (N x 3 or 3: x, y, yaw deg) is in the zone eroded by `margin`
        (default the region's): every point within the margin of it feasible."""
        q = np.asarray(q, float)
        one = q.ndim == 1
        q = q.reshape(-1, 3)
        m = (self.margin if margin is None else margin).array()
        lo = np.stack([ax.index(q[:, k] - m[k]) for k, ax in enumerate(self.data.axes())], -1)
        hi = np.stack([ax.index(q[:, k] + m[k]) for k, ax in enumerate(self.data.axes())], -1)
        shape = np.array(self.data.shape)
        # beyond the grid is the pad (index -1 or n), never feasible; then padded, hi exclusive
        lo = np.clip(lo, -1, shape) + 1
        hi = np.clip(hi, -1, shape) + 2
        S = self._sat
        a0, b0, c0 = lo.T
        a1, b1, c1 = hi.T
        n = (
            S[a1, b1, c1]
            - S[a0, b1, c1]
            - S[a1, b0, c1]
            - S[a1, b1, c0]
            + S[a0, b0, c1]
            + S[a0, b1, c0]
            + S[a1, b0, c0]
            - S[a0, b0, c0]
        )
        out = n == 0
        return bool(out[0]) if one else out

    def depth(self, q=None) -> np.ndarray:
        """Each cell's robustness: Chebyshev distance in grid steps to the nearest cell that
        isn't feasible (or the grid's edge); 0 outside. For placements `q`, their cells'."""
        if q is None:
            return self._depth
        q = np.asarray(q, float).reshape(-1, 3)
        idx = np.stack([ax.index(q[:, k]) for k, ax in enumerate(self.data.axes())], -1)
        ok = np.all((idx >= 0) & (idx < np.array(self.data.shape)), axis=1)
        out = np.zeros(len(q), int)
        out[ok] = self._depth[tuple(idx[ok].T)]
        return out

    @property
    def robust(self) -> tuple[float, float, float] | None:
        """The most robust cell (x, y, yaw deg): the deepest; among equals, the door nearest
        square to the chair, then the most feasible cells within two steps, then the nearest the
        middle of the deepest. None when empty."""
        if self.empty:
            return None
        d = self._depth
        top = np.argwhere(d == d.max())
        mid = top.mean(axis=0)
        yaw = np.abs(self.data.yaw.values[top[:, 2]])
        top = top[yaw == yaw.min()]  # the door square to the chair, as the deployed code assumes
        near = _box_sum(self.feasible.astype(int), 2)
        score = near[tuple(top.T)]
        top = top[score == score.max()]
        i = top[np.argmin(((top - mid) ** 2).sum(axis=1))]
        return tuple(float(ax.values[i[k]]) for k, ax in enumerate(self.data.axes()))

    def extent(self, margin: Margin | None = None) -> dict:
        """The zone's size: feasible cells, the good fraction of the feasible volume (on the
        search lattice), and its x, y, yaw ranges."""
        pts = self._lattice()
        g = pts[self.good(pts, margin)]
        f = pts[self.good(pts, Margin(0.0, 0.0, 0.0))]
        rng = (
            {}
            if not len(g)
            else {
                k: (float(g[:, i].min()), float(g[:, i].max()))
                for i, k in enumerate(("x", "y", "yaw"))
            }
        )
        return {"cells": self.cells, "good_fraction": len(g) / max(len(f), 1), "ranges": rng}

    # ------------------------------------------------------------ empty: why, and what instead

    def explain(self) -> Explanation | None:
        """None when there is a zone; else which task excludes it and the best partial set (the
        fewest tasks dropped, then the most cells)."""
        if not self.empty:
            return None
        ok = {t: self.outcomes[t] == 1 for t in self.tasks}
        nowhere = tuple(t for t in self.tasks if not ok[t].any())
        best = None
        for k in range(1, len(self.tasks)):
            for drop in _combinations(self.tasks, k):
                keep = [t for t in self.tasks if t not in drop]
                n = int(np.all([ok[t] for t in keep], axis=0).sum())
                if n and (best is None or n > best[1]):
                    best = (drop, n, tuple(keep))
            if best:
                break
        labels = {t: self.data.tasks[t].label or t for t in self.tasks}
        if best is None:
            return Explanation(self.tasks, nowhere, nowhere, (), 0, labels)
        return Explanation(self.tasks, best[0], nowhere, best[2], best[1], labels)

    def partial(self) -> PlacementRegion | None:
        """The region for the best partial set (explain()), with this one's settings."""
        e = self.explain()
        if e is None or not e.partial:
            return None
        return self.with_tasks(e.partial)

    def with_tasks(self, tasks) -> PlacementRegion:
        return PlacementRegion(
            self.data,
            tasks,
            margin=self.margin,
            hysteresis=self.hysteresis,
            chair=self.chair,
            robot_min_rate=self.robot_min_rate,
            weights=tuple(self.weights),
            resolution=tuple(self.resolution),
        )

    # ------------------------------------------------------------ the chair's moves

    def chair_in_object(self, q) -> np.ndarray:
        """The footprint's centre in the object's frame (x inward, origin the reference) for
        placements q (N x 3, yaw deg): N x 3 SE(2) (yaw rad)."""
        M = _arr(self.chair.mount)
        ref = np.array([*self.chair.footprint.centre, 0.0])
        base_obj = _compose(M, _rad(q))
        return _compose(_inverse(base_obj), ref)

    def placement_of(self, F) -> np.ndarray:
        """The inverse of chair_in_object: placements (yaw deg) for footprint-centre poses."""
        ref = np.array([*self.chair.footprint.centre, 0.0])
        base_obj = _inverse(_compose(F, _inverse(ref)))
        return _deg(_compose(_inverse(_arr(self.chair.mount)), base_obj))

    def slack(self, q, margin: Margin | None = None, *, step=(0.0025, 0.25)) -> Slack:
        """How far the chair at placement `q` can drive, step sideways and turn on the spot,
        one at a time, and stay in the zone (Slack)."""
        cap = Slack().cap
        q = np.asarray(q, float).reshape(3)
        if not self.good(q, margin):
            return Slack(cap=cap)
        F = self.chair_in_object(q[None])[0]
        out = []
        for axis, (lim, d) in enumerate(((cap[0], step[0]), (cap[0], step[0]), (cap[1], step[1]))):
            s = np.arange(-lim, lim + d / 2, d)
            mv = np.zeros((len(s), 3))
            mv[:, axis] = np.radians(s) if axis == 2 else s
            ok = self.good(self.placement_of(_compose(F, mv)), margin)
            z = len(s) // 2
            lo = z
            while lo > 0 and ok[lo - 1]:
                lo -= 1
            hi = z
            while hi < len(s) - 1 and ok[hi + 1]:
                hi += 1
            out.append((float(s[lo]), float(s[hi])))
        return Slack(out[0], out[1], out[2], cap)

    def slack_around(self, q, margin: Margin | None = None) -> Slack:
        """The slack a guide shows for target q (relative to q): q's own forward / back range,
        and the sideways and turning ranges halfway along it, where the chair settles if it
        drives on into the zone. At a target on the zone's edge (as the nearest point is) the
        other axes' slack there says little: the band would be a sliver on an axis the task
        doesn't care about."""
        s = self.slack(q, margin)
        mid = (s.ahead[0] + s.ahead[1]) / 2.0
        if abs(mid) < 1e-9:
            return s
        F = self.chair_in_object(np.asarray(q, float).reshape(1, 3))
        q2 = self.placement_of(_compose(F, np.array([mid, 0.0, 0.0])))[0]
        s2 = self.slack(q2, margin)
        if s2.ahead == (0.0, 0.0):
            return s
        return Slack(s.ahead, s2.left, s2.yaw, s.cap)

    def _lattice(self) -> np.ndarray:
        axes = []
        for k, ax in enumerate(self.data.axes()):
            r = self.resolution[k]
            axes.append(np.arange(ax.lo + r / 2, ax.hi, r))
        g = np.meshgrid(*axes, indexing="ij")
        return np.stack([a.ravel() for a in g], -1)

    def candidates(self) -> tuple[np.ndarray, np.ndarray]:
        """The target's candidates: lattice points of the zone eroded by (1 + hysteresis) x the
        margin (the margin's zone if that is empty), and their footprint-centre poses."""
        if self._cands is None:
            pts = self._lattice()
            deep = pts[self.good(pts, self.margin.scaled(1.0 + self.hysteresis))]
            if not len(deep):
                deep = pts[self.good(pts)]
            self._cands = (deep, self.chair_in_object(deep))
        return self._cands

    def nearest(self, q, keep=None) -> tuple[np.ndarray, float]:
        """The candidate the chair at placement `q` reaches most cheaply (weights: forward /
        back, sideways, turn) and its cost; `keep` (a previous target) wins unless another is
        clearly cheaper (15% and 0.5)."""
        pts, F = self.candidates()
        if not len(pts):
            raise ValueError("the region is empty")
        Fq = self.chair_in_object(np.asarray(q, float).reshape(1, 3))[0]

        def cost(Fc):
            d = _compose(_inverse(Fq), Fc)
            u = np.stack([d[..., 0] * 100.0, d[..., 1] * 100.0, np.degrees(d[..., 2])], -1)
            return (np.abs(u) * self.weights).sum(-1)  # moves add up: a chair does one at a time

        c = cost(F)
        i = int(np.argmin(c))
        if keep is not None:
            ck = float(cost(self.chair_in_object(np.asarray(keep, float).reshape(1, 3)))[0])
            if self.good(np.asarray(keep, float), self.margin) and ck <= 1.15 * c[i] + 0.5:
                return np.asarray(keep, float), ck
        return pts[i], float(c[i])

    def slice_xy(self, yaw_deg: float, res: float = 0.005) -> tuple:
        """The zone's cross-section at `yaw_deg`: where the reference point (x, y in arm_mount)
        may be with the door at that heading, as outline polygons (((x, y), ...), ...)."""
        import cv2

        xs = np.arange(self.data.x.lo, self.data.x.hi + res, res)
        ys = np.arange(self.data.y.lo, self.data.y.hi + res, res)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        q = np.stack([X.ravel(), Y.ravel(), np.full(X.size, float(yaw_deg))], -1)
        m = self.good(q).reshape(X.shape).astype(np.uint8)
        if not m.any():
            return ()
        cs, _ = cv2.findContours(np.pad(m, 1), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cs:
            c = c.reshape(-1, 2) - 1  # (col = y index, row = x index)
            out.append(tuple((round(float(xs[i]), 4), round(float(ys[j]), 4)) for j, i in c))
        return tuple(out)


def _combinations(items, k):
    import itertools

    return itertools.combinations(items, k)


def _box_sum(a: np.ndarray, r: int) -> np.ndarray:
    """Sum of `a` over the (2r+1)^3 box round each cell (zero-padded)."""
    p = np.pad(a, r)
    out = np.zeros_like(a)
    n0, n1, n2 = a.shape
    for i in range(2 * r + 1):
        for j in range(2 * r + 1):
            for k in range(2 * r + 1):
                out += p[i : i + n0, j : j + n1, k : k + n2]
    return out


def _chebyshev_depth(feasible: np.ndarray) -> np.ndarray:
    """Per cell, the Chebyshev distance (grid steps) to the nearest cell that isn't feasible,
    the outside of the grid counting as not feasible; 0 where not feasible."""
    depth = np.zeros(feasible.shape, int)
    cur = feasible.copy()
    k = 0
    while cur.any():
        k += 1
        depth[cur] = k
        p = np.pad(cur, 1, constant_values=False)
        n0, n1, n2 = cur.shape
        nxt = cur.copy()
        for i in range(3):
            for j in range(3):
                for m in range(3):
                    nxt &= p[i : i + n0, j : j + n1, m : m + n2]
        cur = nxt
    return depth


# ================================================================ bound to a chair and a face


@dataclass(frozen=True)
class ZoneFix:
    """The region's answer for one chair pose (RegionSpot.fix): everything a guide draws.

    inside      in the zone (with hysteresis)
    here        the placement now (x, y, yaw deg: the reference in arm_mount)
    target      the placement to steer to (here when inside)
    goal        base_link's pose in W at the target
    offset      the chair off the target (parking.Offset: at the footprint's centre)
    slack       at the target (Slack): what precision each axis needs
    band        what a guide shows (PlacementRegion.slack_around the target)
    tolerance   the words' tolerance (slack's nearer side per axis, with a floor)
    zone_xy     the zone's cross-section at the target's heading, arm_mount polygons (m)
    tasks       the tasks the zone is for
    box         the box to park inside (parking.ParkBox in W): RegionSpot.box"""

    inside: bool
    here: tuple
    target: tuple
    goal: Pose2D
    offset: Offset
    slack: Slack
    tolerance: Tolerance
    zone_xy: tuple = ()
    tasks: tuple = ()
    band: Slack | None = None
    box: ParkBox | None = None


class RegionSpot:
    """A PlacementRegion bound to the chair and to an appliance's parking.Face: what
    ParkModel(region=...) takes in place of a Spot.

    anchor   the data's reference frame (the handle-bar front, x INTO the appliance) in the
             Face's frame (x out of the face, origin its centre): default the face's centre,
             turned round. For a handle off the centre, Pose2D(0, offset, pi); from a handle
             measured in W, anchor_for(face, handle_W).
    aim      where to steer while outside: "nearest" (the zone's nearest robust point: the
             wrist camera's line-up) or "box" (the most robust cell, the middle of the floor
             box: one fixed place to drive to from far)

    The box (box(face)): the chair's footprint at the most robust cell, grown by the slack
    there (grown_box): "get the chair inside the box".

    fix(pose, face) -> ZoneFix, holding the in/out hysteresis and the last target. Call from one
    thread; reset() between runs."""

    def __init__(self, region: PlacementRegion, anchor: Pose2D = TURNED, *, aim: str = "nearest"):
        if region.empty:
            raise ValueError(f"no zone for {region.tasks}: {region.explain().short()}")
        if aim not in ("nearest", "box"):
            raise ValueError(f"aim {aim!r}: 'nearest' or 'box'")
        self.region = region
        self.anchor = anchor
        self.aim = aim
        self.footprint = region.chair.footprint
        self.box_slack = region.slack(region.robust)
        self.box_footprint = grown_box(self.footprint, self.box_slack)
        self._slices: dict = {}
        self.reset()

    def reset(self) -> None:
        self._inside = False
        self._target = None

    def object_pose(self, face: Face) -> Pose2D:
        """The reference frame in W."""
        return face.frame * self.anchor

    def placement(self, pose: Pose2D, face: Face) -> np.ndarray:
        """Where the chair at `pose` (base_link in W) sees the reference: (x, y, yaw deg)."""
        rel = self.region.chair.mount.inverse() * pose.inverse() * self.object_pose(face)
        return np.array([rel.x, rel.y, math.degrees(rel.yaw)])

    def goal_for(self, q, face: Face) -> Pose2D:
        """base_link in W when the chair sees the reference at placement q."""
        base_obj = self.region.chair.mount * Pose2D(q[0], q[1], math.radians(q[2]))
        return self.object_pose(face) * base_obj.inverse()

    def default_goal(self, face: Face) -> Pose2D:
        """The most robust cell's goal: before the first pose, and the guide's default."""
        return self.goal_for(self.region.robust, face)

    def box(self, face: Face) -> ParkBox:
        """The box to park inside, in W: the grown footprint at the most robust cell's goal."""
        return ParkBox(self.default_goal(face), self.box_footprint)

    def zone_slice(self, yaw_deg: float) -> tuple:
        key = round(float(yaw_deg) * 2.0) / 2.0  # 0.5 deg
        if key not in self._slices:
            if len(self._slices) > 256:
                self._slices.clear()
            self._slices[key] = self.region.slice_xy(key)
        return self._slices[key]

    def fix(self, pose: Pose2D, face: Face) -> ZoneFix:
        r = self.region
        q = self.placement(pose, face)
        leave = r.margin.scaled(1.0 - r.hysteresis)
        self._inside = bool(r.good(q, leave if self._inside else r.margin))
        if self._inside:
            target = q
            self._target = None
        elif self.aim == "box":
            target = np.asarray(r.robust, float)
        else:
            target, _ = r.nearest(q, self._target)
            self._target = target
        goal = self.goal_for(target, face)
        sl = r.slack(target)
        return ZoneFix(
            self._inside,
            tuple(float(v) for v in q),
            tuple(float(v) for v in target),
            goal,
            offset(pose, goal, self.footprint),
            sl,
            sl.tolerance(),
            self.zone_slice(target[2]),
            r.tasks,
            r.slack_around(target),
            self.box(face),
        )


def anchor_for(face: Face, handle_W, inward_yaw: float | None = None) -> Pose2D:
    """RegionSpot's anchor for a reference point (the handle-bar front) measured in W: its
    position, and the door's inward heading (default: into the face, face.yaw + pi)."""
    yaw = face.yaw + math.pi if inward_yaw is None else inward_yaw
    return face.frame.inverse() * Pose2D(float(handle_W[0]), float(handle_W[1]), yaw)


def describe(region: PlacementRegion) -> dict:
    """Numbers for a report: the robust cell, its slack, the zone's size."""
    if region.empty:
        e = region.explain()
        return {
            "tasks": region.tasks,
            "empty": True,
            "excluded_by": e.excluded_by,
            "partial": e.partial,
            "partial_cells": e.partial_cells,
        }
    rb = region.robust
    return {
        "tasks": region.tasks,
        "cells": region.cells,
        "robust": rb,
        "robust_depth": int(region.depth(rb)[0]),
        "slack_at_robust": region.slack(rb),
        **region.extent(),
    }


def main(argv=None) -> int:
    """python -m ramms_ui_tools.placement RESULTS_DIR --appliance fridge --out fridge.json"""
    import argparse

    ap = argparse.ArgumentParser(description="kitchen placement grid results -> placement data")
    ap.add_argument("results", help="a results/ directory of <task>.jsonl")
    ap.add_argument("--appliance", required=True, choices=sorted(APP_TASKS))
    ap.add_argument("--mount", type=float, default=0.502)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    data = convert_grid_results(args.results, args.appliance, mount=args.mount)
    path = data.save(args.out)
    reg = PlacementRegion(data)
    print(
        f"{path}: {data.appliance} mount {data.mount_m}, tasks {list(data.tasks)}, "
        f"{reg.cells} cells where all work"
    )
    return 0


__all__ = [
    "APP_TASKS",
    "Axis",
    "ChairMount",
    "Explanation",
    "FORMAT",
    "GEN15",
    "GEN15_FOOTPRINT",
    "Margin",
    "PlacementData",
    "PlacementRegion",
    "REPORT_REQUIRE",
    "ROBOT",
    "RegionSpot",
    "SIM",
    "Slack",
    "anchor_for",
    "grown_box",
    "TaskInfo",
    "ZoneFix",
    "convert_grid_results",
    "describe",
    "load_placement",
    "placement_from_front",
    "robot_rows",
]

if __name__ == "__main__":
    raise SystemExit(main())
