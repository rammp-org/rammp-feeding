"""Replay every recorded guarded move through the engine's own guards, offline: which would stop, which stops were
false, which real contacts they would miss, and how close the moves that did not stop came to the limit.

    python3 -m rammp_feeding.guard_replay ROOT_OR_RUN [...] [--config-from RUN] [--truth FILE] [--moves]
    RAMMP_SET="force.stand.across_n=4.0" python3 -m rammp_feeding.guard_replay /srv/rammp_feeding/runs

What it reads, per run folder (record.enabled; every guarded move since 0.8.x writes both):
  *_force_<label>.npz  the guard's readings as it judged them (trace [t, fx fy fz from its zero], 50 Hz /ee_state,
                       each reading once), its limits, axis, baseline and t0
  *_arm_<label>.npz    the arm's joints and joint torques as Arm.run polled them (t, q, tau, t0, cmd_q, cmd_t)
  config.yaml          the run's effective config (--config-from: the guard settings of one run, the robot's today)
The force guards are the engine's ForceGuard itself, fed the recorded readings in order and the joints polled with
each (the approach's axis turns with the tool: its axis_of from the joints); the torque guard is arm.TorqueGuard fed
the recorded torques. With the settings each record was made with (--as-recorded) every recorded stop comes back at
the same reading (the self-check: tests/unit_guard_replay.py).

The settings replayed (default): the engine's config as loaded (config/ + RAMMP_SET), or --config-from RUN's. The
truth: a stop inside its move's contact zone (the last bottomed/seat/landed distance before the move's end: the
contact the move is meant to end on) is intended; one outside it is false unless the truth file says contact. The
truth file (tests/data/guard_truth.json) holds what the logs' labels, the people at the robot and the wrist frames
said about the others, keyed "<run>/<label>@<t0>" (t0: the guard's, to 0.01 s): {"truth": "contact" | "free", "why"}.
A contact the replayed guard does not stop by the end of its trace (the arm stopped there) is counted missed.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from rammp_feeding import config as C
from rammp_feeding.config import cfg

TRUTH = Path(__file__).resolve().parent.parent / "tests" / "data" / "guard_truth.json"

# record label -> guard family (the engine's own labels: fork._into, deliver.approach, drinking's actions)
FAMILY = {"into_the_opening": "stand", "into_the_stand": "stand", "approach": "approach",
          "into_the_handle": "insert", "set_the_cup_down": "set_down", "back_to_the_delivery_look": "back_off",
          "back_to_drink_deliver": "back_off", "poke": "poke"}
# the moves at the fork's stand under guards.torque_step_nm.fork (fork._straight, torque_stop on)
TORQUE_FORK = ("into_the_opening", "lift_the_fork", "into_the_stand", "up_to_the_computed_depth",
               "in_through_the_open_side", "rise_clear_of_the_holder")


def _get(d, key, default=None):
    for k in key.split("."):
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


class Settings:
    """The guard keys, from the engine's cfg or a run's config.yaml (with each key's code default under it)."""

    def __init__(self, conf: dict | None = None):
        self.conf = conf

    def __call__(self, key, default=None):
        if self.conf is None:
            return cfg.get(key, default)
        return _get(self.conf, key, cfg.get(key, default))


def _load(p):
    try:
        with np.load(p, allow_pickle=True) as d:
            return {k: d[k] for k in d.files}
    except Exception:  # noqa: BLE001  (a truncated record: skipped)
        return None


def _label(p, kind):
    return os.path.basename(p).split("_%s_" % kind, 1)[1][:-4]


def _ftime(p):
    h = os.path.basename(p).split("_", 1)[0]
    return int(h[:2]) * 3600 + int(h[2:4]) * 60 + float(h[4:])


def run_dirs(paths) -> list[Path]:
    """Run folders under each path (a run itself: it has a log.txt or events.jsonl), sorted by name."""
    out = []
    for p in map(Path, paths):
        if (p / "events.jsonl").exists() or (p / "log.txt").exists():
            out.append(p)
        else:
            out += [d for d in sorted(p.iterdir()) if d.is_dir() and ((d / "events.jsonl").exists() or
                                                                      (d / "log.txt").exists())]
    return sorted(set(out), key=lambda d: d.name)


@dataclass
class Move:
    run: Path
    label: str
    f: dict | None                      # the force guard's record (None: a move with only the torque guard)
    a: dict | None                      # the arm's
    conf: dict = field(default_factory=dict)

    @property
    def family(self) -> str:
        return FAMILY.get(self.label, "other")

    @property
    def t0(self) -> float:
        f = self.f or {}
        return float(f["t0"]) if "t0" in f else (float(self.a["t0"]) if self.a is not None and "t0" in self.a else 0.0)

    @property
    def key(self) -> str:
        return "%s/%s@%.2f" % (self.run.name, self.label, self.t0)

    def arm_times(self):
        a = self.a
        return None if a is None else np.asarray(a["t"], float) + float(a["t0"] if "t0" in a else 0.25)


def moves(run: Path) -> list[Move]:
    """The run's guarded moves: each force record with the arm record of the same move (same label, started within
    3.5 s after it), and each arm record under the fork's torque guard without one."""
    files = sorted(glob.glob(str(run / "**" / "*.npz"), recursive=True))
    arms = [(p, _load(p)) for p in files if "_arm_" in os.path.basename(p)]
    try:
        conf = yaml.safe_load((run / "config.yaml").read_text()) or {}
    except (OSError, yaml.YAMLError):
        conf = {}
    out, used = [], set()
    for p in (p for p in files if "_force_" in os.path.basename(p)):
        f = _load(p)
        if f is None or "trace" not in f:
            continue
        lab, best = _label(p, "force"), None
        for ap, a in arms:
            if a is None or _label(ap, "arm") != lab:
                continue
            dt = (float(a["t0"]) - float(f["t0"])) if "t0" in f and "t0" in a else _ftime(ap) - _ftime(p)
            if -0.5 < dt < 3.5 and (best is None or abs(dt) < abs(best[0])):
                best = (dt, ap, a)
        if best is not None:
            used.add(best[1])
        out.append(Move(run, lab, f, best[2] if best else None, conf))
    for ap, a in arms:
        if ap not in used and a is not None and _label(ap, "arm") in TORQUE_FORK:
            out.append(Move(run, _label(ap, "arm"), None, a, conf))
    return out


# ------------------------------------------------------------------ the force guards
class _Robot:
    """ForceGuard's robot: the reading being replayed."""
    now = None

    def ee_wrench(self, max_age_s, wait_s=0.0):
        return self.now


def guard_kwargs(m: Move, S: Settings, as_recorded: bool = False) -> dict:
    """ForceGuard's arguments for this move as the engine builds them under settings S (or as recorded)."""
    f = m.f
    ax = np.asarray(f["axis"], float)
    ax = ax if np.linalg.norm(ax) > 0 else None
    if as_recorded:
        lim = [None if not np.isfinite(v) else float(v) for v in f["limits"]]
        bs = np.asarray(f.get("baseline_s", [np.nan, np.nan]), float)
        return dict(limit_n=lim[0], along_n=lim[1], across_n=lim[2], axis=ax,
                    baseline_s=None if not np.all(np.isfinite(bs)) else (float(bs[0]), float(bs[1])),
                    now_samples=int(f.get("now_samples", 1)), blank_s=float(f.get("blank_s", 0.0)))
    fam = m.family
    kw = dict(limit_n=None, along_n=None, across_n=None, axis=ax)
    if fam == "approach":
        along = S("delivery.approach_along_n", None)
        if along is None:
            kw.update(limit_n=float(S("delivery.approach_n", 4.0)), axis=None)
        else:
            ac = S("delivery.approach_across_n", None)
            kw.update(along_n=float(along), across_n=None if ac is None else float(ac))
    elif fam == "stand":
        kw.update(along_n=float(S("force.stand.along_n", 3.0)), across_n=float(S("force.stand.across_n", 3.0)))
    elif fam == "insert":
        v = S("drinking.grasp.insert_guard_n", 2.5)
        kw.update(along_n=float(v), across_n=float(v))
    elif fam == "set_down":
        kw.update(along_n=float(S("drinking.set_down.along_n", 2.5)), across_n=float(S("drinking.set_down.across_n",
                                                                                        3.0)))
    elif fam == "back_off":
        kw.update(limit_n=float(S("delivery.back_off_n", 5.0)), axis=None)
    elif fam == "poke":
        kw.update(along_n=float(S("acquisition.poke.above_food_n", 3.0)))
    else:
        return guard_kwargs(m, S, as_recorded=True)
    if bool(S("force.moving.use", False)):          # (ForceGuard's own rule: every guard naming no baseline)
        kw.update(baseline_s=tuple(S("force.moving.baseline_s", [0.2, 0.5])),
                  now_samples=int(S("force.moving.now_samples", 3)), blank_s=float(S("force.moving.blank_s", 0.0)))
    else:
        kw.update(baseline_s=None, now_samples=1, blank_s=0.0)
    return kw


@dataclass
class Result:
    stop: str | None                    # the guard's reason, None: it let the move run to its end
    t_stop: float | None                # the reading it stopped on, s from the guard's t0
    peak_along: float                   # the most back along / across / magnitude it judged (to the stop)
    peak_across: float
    peak_mag: float
    to_end_m: float | None              # the tool's distance to the move's end at the stop (or the end of the record)
    judged: np.ndarray                  # [t from t0, along, across, magnitude] per reading judged


def replay_force(m: Move, S: Settings | None = None, as_recorded: bool = False, **over) -> Result:
    """The move's readings through force.ForceGuard (the engine's, as built under S), in order, each with the joints
    Arm.run polled just before it."""
    from rammp_feeding import force
    S = S or Settings()
    keys = {"force.trip_samples": int(S("force.trip_samples", 2)),
            "force.smooth_samples": int(S("force.smooth_samples", 1) or 1)}
    if as_recorded:
        keys["force.trip_samples"] = int(_get(m.conf, "force.trip_samples", 2))
        keys["force.smooth_samples"] = int(_get(m.conf, "force.smooth_samples", 1) or 1)
    old = {k: cfg.get(k, KeyError) for k in keys}
    for k, v in keys.items():
        C._set(cfg, k, v)
    judged = []

    class Logged(force.ForceGuard):
        def parts(self, f):
            b, a = super().parts(f)
            judged.append([self._last, np.nan if b is None else b, np.nan if a is None else a,
                           float(np.linalg.norm(f))])
            return b, a

    try:
        kw = guard_kwargs(m, S, as_recorded)
        kw.update(over)
        axis_of = None
        if m.family == "approach" and m.a is not None and (kw.get("axis") is not None or not as_recorded) \
                and (kw.get("along_n") is not None or kw.get("across_n") is not None):
            from rammp_feeding.certify import default_urdf
            from rammp_feeding.kinematics import Chain
            kin = _chain(default_urdf)
            axis_of = lambda q: kin.fk(q)[1][:, 2]                                    # noqa: E731 (the tool's z)
            kw["axis"] = axis_of(list(m.a["q"][0]))
        rob = _Robot()
        g = Logged(rob, m.label, axis_of=axis_of, **kw)
        g.base, g.t0 = np.zeros(6), m.t0
        at = m.arm_times()
        stop = ts = None
        for row in np.asarray(m.f["trace"], float):
            t = m.t0 + float(row[0])
            rob.now = (t, np.concatenate([row[1:4], np.zeros(3)]))
            q = None
            if at is not None and len(at):
                q = list(m.a["q"][max(0, int(np.searchsorted(at, t)) - 1)])
            why = g(q, None, None)
            if why:
                stop, ts = why, t
                break
    finally:
        for k, v in old.items():
            if v is KeyError:
                _unset(cfg, k)
            else:
                C._set(cfg, k, v)
    J = np.array(judged, float).reshape(-1, 4)
    if len(J):
        J[:, 0] -= m.t0
    pk = lambda c: float(np.nanmax(J[:, c])) if len(J) and np.isfinite(J[:, c]).any() else float("nan")  # noqa: E731
    return Result(stop, None if ts is None else ts - m.t0, pk(1), pk(2), pk(3), to_end(m, ts), J)


_CHAIN = {}


def _chain(default_urdf):
    from rammp_feeding.kinematics import Chain
    if "k" not in _CHAIN:
        _CHAIN["k"] = Chain(default_urdf().read_text())
    return _CHAIN["k"]


def _unset(d, dotted):
    parts = dotted.split(".")
    for p in parts[:-1]:
        d = d.get(p, {})
    d.pop(parts[-1], None)


def to_end(m: Move, t_abs: float | None) -> float | None:
    """The tool's distance to where its move was sent (the last commanded joints), at t_abs (None: at the record's
    end)."""
    a = m.a
    if a is None or "cmd_q" not in a or not len(a["q"]):
        return None
    from rammp_feeding.certify import default_urdf
    kin = _chain(default_urdf)
    at = m.arm_times()
    k = len(at) - 1 if t_abs is None else max(0, int(np.searchsorted(at, t_abs)) - 1)
    return float(np.linalg.norm(kin.fk(list(a["cmd_q"][-1]))[0] - kin.fk(list(a["q"][k]))[0]))


# ------------------------------------------------------------------ the joint-torque guard
def replay_torque(m: Move, limit: float, zone_m: float = 0.0):
    """arm.TorqueGuard over the move's recorded torques: (joint 1-based, from, to, t from the arm's t0) of its first
    stop, or None; and its largest step on the way while the tool was more than zone_m + 5 mm from the move's end (the
    free-air margin's measure: the end's own contact left out)."""
    from rammp_feeding.arm import TorqueGuard
    g = TorqueGuard(float(limit))
    tau, t = np.asarray(m.a["tau"], float), np.asarray(m.a["t"], float)
    far = _ends(m, m.arm_times()) > zone_m + 0.005
    big = 0.0
    for k in range(len(tau)):
        hit = g.update(tau[k])
        if far[k]:
            for h in g.hist:
                if len(h) == h.maxlen:
                    big = max(big, abs(h[-1] - float(np.median(list(h)[: g.span]))))
        if hit:
            return (hit[0] + 1, hit[2], hit[1], float(t[k])), big
    return None, big


# ------------------------------------------------------------------ the verdicts
def contact_zone_m(m: Move, S: Settings) -> float:
    """How close to its end a move is meant to end on contact (a stop there is the move's end, not a false trip)."""
    lab = m.label
    if lab == "into_the_opening":
        return float(S("force.stand.bottomed_within_m", 0.008))
    if lab == "into_the_stand":
        return float(S("utensil.pick.seat_tol_m", 0.01))
    if lab == "set_the_cup_down":
        return float(S("drinking.set_down.landed_within_m", 0.015))
    if lab == "poke":
        return float(S("acquisition.poke.slow_zone_m", 0.025))
    if lab == "into_the_handle":                         # (the fingertips reach the handle's face in its last 30 mm)
        return 0.030
    return 0.0


def load_truth(path: Path | None) -> dict:
    p = Path(path) if path else TRUTH
    if not p.exists():
        return {}
    return {k: v for k, v in json.loads(p.read_text()).items() if not k.startswith("_")}


def verdict(m: Move, stopped: bool, to_end_m: float | None, truth: dict, S: Settings) -> str:
    """intended (the move's own end by contact) / contact (a real one, stopped) / false / unknown -- for a stop;
    free / missed (a contact not stopped) -- for a move that ran on."""
    t = truth.get(m.key, {}).get("truth")
    if stopped:
        if t == "contact":
            return "contact"
        if t == "free":
            return "false"
        if to_end_m is not None and to_end_m <= contact_zone_m(m, S) + 0.0015:
            return "intended"
        return "false" if m.family in ("stand", "insert", "set_down", "torque") else "unknown"
    return "missed" if t == "contact" else "free"


def _ends(m: Move, t_abs) -> np.ndarray:
    """The tool's distance to its move's end (the last commanded joints) at each time in t_abs (inf: no record)."""
    a, t_abs = m.a, np.asarray(t_abs, float)
    if a is None or "cmd_q" not in a or not len(a["q"]):
        return np.full(len(t_abs), np.inf)
    from rammp_feeding.certify import default_urdf
    kin = _chain(default_urdf)
    end = kin.fk(list(a["cmd_q"][-1]))[0]
    at = m.arm_times()
    d = np.array([np.linalg.norm(end - kin.fk(list(q))[0]) for q in a["q"]])
    return d[np.clip(np.searchsorted(at, t_abs) - 1, 0, len(at) - 1)]


def persistent(x: np.ndarray, n: int) -> np.ndarray:
    """What a trip on n readings in a row sees: the least of each reading and the n-1 before it."""
    x = np.asarray(x, float)
    if n <= 1 or len(x) < n:
        return x if n <= 1 else np.full(len(x), np.nan)
    W = np.lib.stride_tricks.sliding_window_view(x, n)
    with np.errstate(invalid="ignore"):
        lo = np.where(np.isnan(W).all(1), np.nan, np.nanmin(np.where(np.isnan(W), np.inf, W), axis=1))
    return np.concatenate([np.full(n - 1, np.nan), lo])


def _outcome(m: Move, t0_abs: float) -> str | None:
    """The run's own `move` event for this arm move (its outcome: done, or the reason it stopped)."""
    p = m.run / "events.jsonl"
    try:
        lines = p.read_text().splitlines()
    except OSError:
        return None
    lab = m.label.replace("_", " ")
    best = None
    for line in lines:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("kind") == "move" and e.get("label", "").replace("_", " ") == lab:
            dt = float(e["t"]) - float(e.get("seconds", 0.0)) - t0_abs
            if abs(dt) < 1.0 and (best is None or abs(dt) < best[0]):
                best = (abs(dt), str(e.get("outcome")))
    return None if best is None else best[1]


def evaluate(runs, S: Settings | None = None, truth: dict | None = None, as_recorded: bool = False) -> list[dict]:
    """One row per guarded move: family, key, the replayed stop and its verdict, peaks, the free-air peaks (as the
    trip rule sees them: trip_samples readings in a row; outside the move's contact zone and the last 0.25 s before
    a stop), the recorded stop."""
    S = S or Settings()
    truth = load_truth(None) if truth is None else truth
    n_trip = int(S("force.trip_samples", 2))
    rows = []
    for run in run_dirs(runs):
        for m in moves(run):
            if m.f is not None and m.family != "other":
                r = replay_force(m, S if not as_recorded else Settings(m.conf), as_recorded)
                rec = float(m.f.get("trip_t", np.nan)) if "trip_t" in m.f else float("nan")
                v = verdict(m, r.stop is not None, r.to_end_m, truth, S)
                J = r.judged
                keep = _ends(m, J[:, 0] + m.t0) > contact_zone_m(m, S) + 0.005 if len(J) else np.zeros(0, bool)
                if r.t_stop is not None and v != "false":
                    keep &= J[:, 0] < r.t_stop - 0.25
                if v == "missed":
                    keep &= False
                P = [persistent(J[:, c], n_trip) for c in (1, 2, 3)] if len(J) else [np.zeros(0)] * 3
                lim = {k: v_ for k, v_ in guard_kwargs(m, S, as_recorded).items() if k != "axis"}
                rows.append(dict(family=m.family, key=m.key, stop=r.stop, verdict=v, to_end_mm=None if r.to_end_m is
                                 None else round(1000 * r.to_end_m, 1), along=r.peak_along, across=r.peak_across,
                                 mag=r.peak_mag, free_along=_nanmax(P[0][keep]), free_across=_nanmax(P[1][keep]),
                                 free_mag=_nanmax(P[2][keep]), limits=lim,
                                 recorded_stop=None if not math.isfinite(rec) else round(rec - m.t0, 3),
                                 t_stop=r.t_stop))
            if m.a is not None and m.label in TORQUE_FORK and "tau" in m.a and len(m.a["tau"]) >= 9:
                lim = float(_get(m.conf, "guards.torque_step_nm.fork", 3.0) if as_recorded else
                            S("guards.torque_step_nm.fork", 3.0))
                zone = contact_zone_m(m, S) if m.label in ("into_the_opening", "into_the_stand") else 0.0
                hit, big = replay_torque(m, lim, zone)
                at = m.arm_times()
                key = "%s/%s@torque%.2f" % (m.run.name, m.label, float(at[0]) if len(at) else 0.0)
                out = _outcome(m, float(at[0]) if len(at) else 0.0) or ""
                own, _ = replay_torque(m, float(_get(m.conf, "guards.torque_step_nm.fork", 3.0)))
                if own is not None and "torque stepped" not in out and out:
                    continue                                    # (run unguarded: a way out after a stop, `away`)
                te = None if hit is None else to_end(m, float(m.a["t0"] if "t0" in m.a else 0.25) + hit[3])
                v = "free"
                if hit is not None:
                    t = truth.get(key, {}).get("truth")
                    within = S("utensil.pick.torque_bottomed_within_m", None)
                    if m.label == "into_the_stand" and te is not None and \
                            te <= float(S("utensil.pick.seat_tol_m", 0.01)) + 0.0015:
                        v = "intended"                          # (fork.lower_step: seated by torque)
                    elif m.label == "into_the_opening" and within is not None and te is not None \
                            and te <= float(within) + 0.0015:
                        v = "intended"                          # (fork.in_step: bottomed by torque)
                    elif t in ("contact", "free"):
                        v = "contact" if t == "contact" else "false"
                    else:
                        v = "unknown"
                rows.append(dict(family="torque_fork", key=key,
                                 stop=None if hit is None else "joint %d torque stepped %.2f -> %.2f N.m" % hit[:3],
                                 verdict=v, to_end_mm=None if te is None else round(1000 * te, 1), along=big,
                                 across=float("nan"), mag=float("nan"),
                                 free_along=big, free_across=float("nan"),
                                 free_mag=float("nan"), limits=dict(step_nm=lim), recorded_stop=None,
                                 t_stop=None if hit is None else hit[3]))
    return rows


def _nanmax(x):
    x = np.asarray(x, float)
    return float(np.nanmax(x)) if len(x) and np.isfinite(x).any() else float("nan")


def summary(rows: list[dict]) -> list[dict]:
    """Per family: moves; stops by verdict; the free-air margin (the limit less the most judged where nothing
    touched, along / across / magnitude); the most judged at a real contact's stop."""
    out = []
    for fam in sorted({r["family"] for r in rows}):
        R = [r for r in rows if r["family"] == fam]
        n = lambda v: sum(1 for r in R if r["verdict"] == v)                         # noqa: E731
        lim = R[-1]["limits"]
        free = [r for r in R if r["verdict"] in ("free", "intended")]     # (a contact's own step is no margin)

        def margin(part, key):
            vals = [r["free_" + part] for r in free if math.isfinite(r["free_" + part])]
            L = lim.get(key) if fam != "torque_fork" else lim.get("step_nm")
            return None if L is None or not vals else round(float(L) - max(vals), 2)
        out.append(dict(family=fam, moves=len(R), stops=sum(1 for r in R if r["stop"]), intended=n("intended"),
                        contact=n("contact"), false=n("false"), unknown=n("unknown"), missed=n("missed"),
                        margin_along=margin("along", "along_n") if fam != "torque_fork" else margin("along", None),
                        margin_across=margin("across", "across_n"), margin_mag=margin("mag", "limit_n"),
                        worst_contact=max([r["along"] if r["family"] != "back_off" else r["mag"] for r in R
                                           if r["verdict"] == "contact"] or [float("nan")]),
                        limits={k: v for k, v in lim.items() if k in ("limit_n", "along_n", "across_n", "step_nm",
                                                                       "baseline_s")}))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m rammp_feeding.guard_replay", description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+", help="run folders, or folders of them (/srv/rammp_feeding/runs)")
    ap.add_argument("--config-from", help="the guard settings of this run's config.yaml (else config/ + RAMMP_SET)")
    ap.add_argument("--as-recorded", action="store_true", help="each record's own settings (the self-check)")
    ap.add_argument("--truth", help="the truth file (default tests/data/guard_truth.json)")
    ap.add_argument("--moves", action="store_true", help="every move, not just the stops")
    ap.add_argument("--json", help="the rows and the summary here")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="a setting over the config's (YAML value; e.g. utensil.pick.torque_bottomed_within_m=null "
                         "for the rule before 0.8.38)")
    o = ap.parse_args(argv)
    conf = yaml.safe_load(Path(o.config_from, "config.yaml").read_text()) if o.config_from else None
    if o.set:
        conf = conf if conf is not None else {}           # (the rest from cfg)
        for kv in o.set:
            k, v = kv.split("=", 1)
            C._set(conf, k, yaml.safe_load(v))
    S = Settings(conf) if conf is not None else Settings()
    rows = evaluate(o.paths, S, load_truth(o.truth), o.as_recorded)
    for r in rows:
        if o.moves or r["stop"]:
            print("%-11s %-58s %-9s %-62s %s mm to the end" % (r["family"], r["key"][:58], r["verdict"],
                                                                (r["stop"] or "ran on")[:62], r["to_end_mm"]))
    print()
    print("%-11s %5s %5s %8s %7s %5s %7s %6s  %-26s %s" % ("guard", "moves", "stops", "intended", "contact", "false",
                                                         "unknown", "missed", "free-air margin (along/across/|F|)",
                                                         "limits"))
    S_ = summary(rows)
    for s in S_:
        print("%-11s %5d %5d %8d %7d %5d %7d %6d  %-26s %s" % (s["family"], s["moves"], s["stops"], s["intended"],
                                                             s["contact"], s["false"], s["unknown"],
                                                             s["missed"], "%s / %s / %s" % (s["margin_along"],
                                                                                            s["margin_across"],
                                                                                            s["margin_mag"]),
                                                             s["limits"]))
    if o.json:
        Path(o.json).write_text(json.dumps(dict(rows=rows, summary=S_), default=float, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
