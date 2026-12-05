"""rammp kit eval -- one run's record judged against numbers, in a couple of seconds, no AI in the loop.

    rammp kit eval [TEST] [--run DIR|NAME] [--with KEY=VALUE ...] [--expect trip|clear|refuse] [--gauge N] [--compare]
                   [--rest] [--answer KEY=VALUE ...]

TEST (default: from the run's command): find-fork, pick-fork, put-fork, force, touch, hold, retime, swing, bite,
overlook, drink, poses, general. Every test also prints the general part: each move's planned and actual seconds and outcome,
the least joint margin on any move, refusals, re-timing fallbacks. A number only a person can read (a force gauge, did
the piece stay on) is asked for, or given with --gauge / --with. Exit 0 PASS, 1 FAIL, 2 no run. The verdict and the
numbers given are kept in the run folder as kit_eval.json.

--expect says the outcome the test is meant to have, for a test whose right result is a stop: `force --expect trip`
(a guard stopped the move on contact: rc 8 and a refused presentation are then the right result, not failures),
`find-fork --expect refuse` (the finder refused: no fork block, or the opening turned past max_turn_deg). Without it a
stop, a refusal or an rc other than 0 is a FAIL, as before.

The criteria: config/kit/criteria.yaml, under kit.criteria in the site's files, then --with.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from rammp_feeding import config as C

RUN_RE = re.compile(r"^\d{8}_\d{6}_")
# rammp-drink names its run folder "drink_" + its command (rammp_drinking/cli.py: record.session), dashes as underscores
DRINK_RUNS = tuple("drink_" + c.replace("-", "_") for c in (
    "drink", "pick", "sip", "put-down", "find-handle", "detect-drink", "pickup-drink", "face-user", "detect-mouth",
    "approach-drink", "sip-wait", "retract-drink", "place-drink", "release-drink", "putdown-drink"))
# the run folders each test reads first (rammp <command> names its folder after it; the node's: meal)
WHAT = {"find-fork": ("find-fork", "pick-fork"), "pick-fork": ("pick-fork",), "put-fork": ("put-fork",),
        "force": ("deliver", "feed", "meal", "acquire", "pick-fork", "put-fork", "bite", *DRINK_RUNS, "test", "test_fork"),
        "hold": ("deliver", "feed", "meal", "test"), "retime": ("feed", "meal", "deliver", "home", "pick-fork",
                                                                  "put-fork", "detect", "test", "test_fork"),
        "swing": ("deliver", "feed", "meal", "test"), "bite": ("feed", "meal", "deliver", "test"),
        "overlook": ("detect", "perceive", "feed", "meal"), "drink": DRINK_RUNS,
        "poses": ("home", "state", "capture", "detect", "find-fork", "deliver"), "general": (),
        "touch": ("touch-table", "pick-fork", "put-fork", "acquire", "feed", "meal", *DRINK_RUNS, "test", "test_fork")}
AUTO = {"find-fork": "find-fork", "pick-fork": "pick-fork", "put-fork": "put-fork", "deliver": "bite", "feed": "bite",
        "meal": "bite", "detect": "overlook", "perceive": "overlook", "test": "bite", "test_fork": "pick-fork",
        "touch-table": "touch",
        **{r: "drink" for r in DRINK_RUNS}}


@dataclass
class Check:
    name: str
    ok: bool | None           # None: information, not judged
    value: str
    criterion: str = ""

    def __post_init__(self):
        self.ok = None if self.ok is None else bool(self.ok)     # (numpy's bools: kept as JSON)


@dataclass
class Run:
    dir: Path
    session: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    log: list = field(default_factory=list)
    config: dict = field(default_factory=dict)

    @classmethod
    def load(cls, d: Path) -> "Run":
        r = cls(Path(d))
        for name, attr in (("session.json", "session"),):
            try:
                setattr(r, attr, json.loads((r.dir / name).read_text()))
            except (OSError, ValueError):
                pass
        for line in _lines(r.dir / "events.jsonl"):
            try:
                r.events.append(json.loads(line))
            except ValueError:
                pass
        r.log = _lines(r.dir / "log.txt")
        try:
            r.config = yaml.safe_load((r.dir / "config.yaml").read_text()) or {}
        except (OSError, yaml.YAMLError):
            pass
        return r

    @property
    def what(self) -> str:
        return self.session.get("what") or self.dir.name[16:]

    def kind(self, *kinds) -> list[dict]:
        return [e for e in self.events if e.get("kind") in kinds]

    def cfg(self, dotted, default=None):
        node = self.config
        for p in dotted.split("."):
            if not isinstance(node, dict) or p not in node:
                return default
            node = node[p]
        return node

    def files(self, pattern: str) -> list[Path]:
        return sorted(self.dir.rglob(pattern))

    def json(self, name: str) -> dict | None:
        fs = self.files(name)
        if not fs:
            return None
        try:
            return json.loads(fs[-1].read_text())
        except (OSError, ValueError):
            return None


def _lines(p: Path) -> list[str]:
    try:
        return p.read_text().splitlines()
    except OSError:
        return []


def runs_dir() -> Path:
    return Path(str(C.cfg.deployment.runs_dir))


def all_runs(root: Path | None = None) -> list[Path]:
    root = root or runs_dir()
    return sorted(p for p in root.iterdir() if p.is_dir() and RUN_RE.match(p.name)) if root.is_dir() else []


def pick_run(test: str | None, given: str | None) -> Path | None:
    """--run (a folder, or a name under runs_dir), else the latest run whose command the test reads (else the latest)."""
    if given:
        p = Path(given)
        if p.is_dir():
            return p
        p = runs_dir() / given
        return p if p.is_dir() else None
    rs = all_runs()
    want = WHAT.get(test or "", ())
    for p in reversed(rs):
        if not want or p.name[16:] in want:
            return p
    return rs[-1] if rs else None


def criteria(withs: list[str], run: Run) -> dict:
    c = yaml.safe_load((C.CONFIG / "kit" / "criteria.yaml").read_text())
    C._merge(c, json.loads(json.dumps(C.cfg.get("kit.criteria", {}) or {})))
    for w in withs:
        k, _, v = w.partition("=")
        node = c
        parts = k.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(v)
    return c


def number(prompt: str, given: float | None, ask: bool) -> float | None:
    if given is not None:
        return given
    if not ask or not sys.stdin.isatty():
        return None
    got = input("  %s (Enter to skip): " % prompt).strip()
    try:
        return float(got) if got else None
    except ValueError:
        return None


def yesno(prompt: str, given: str | None, ask: bool) -> str | None:
    if given is not None:
        return given
    if not ask or not sys.stdin.isatty():
        return None
    return input("  %s (Enter to skip): " % prompt).strip().lower() or None


# ------------------------------------------------------------------ what every run shows
def margin(q, limits: dict) -> float:
    return min(float(lim) - abs(float(q[int(j) - 1])) for j, lim in limits.items())


def moves(run: Run) -> list[dict]:
    """Each move: its event (label, planned_s, seconds, outcome) with its telemetry file where it has one."""
    npz = {p.name.split("_", 1)[1][:-4]: p for p in run.files("*_arm_*.npz")}
    out = []
    for e in run.kind("move"):
        key = "arm_" + "".join(c if c.isalnum() else "_" for c in e["label"])[:40]
        out.append(dict(e, npz=npz.get(key)))
    return out


def telemetry(p: Path | None) -> dict | None:
    if p is None:
        return None
    try:
        with np.load(p) as z:
            return {k: z[k] for k in z.files}
    except (OSError, ValueError):
        return None


def general(run: Run, c: dict, o=None) -> list[Check]:
    out = []
    lim = {int(k): float(v) for k, v in c["joint_limits_deg"].items()}
    # --expect trip: a guard stopping the move on contact is the right result. Its stop, the refused presentation and
    # rc 8 that follow are then expected -- only where the run's own force_stop events say a guard did stop it
    stops = run.kind("force_stop")
    guarded = bool(stops) and getattr(o, "expect", None) == "trip"
    stopped_labels = {s.get("label") for s in stops} if guarded else set()
    touched = {e.get("label") for e in run.kind("touch") if e.get("met") in ("along", "torque")   # (force.touch: met on
               and e.get("expect") != "nothing"}                                                 # purpose; a pass-through not)
    meant = {e.get("label"): e for e in run.kind("stop_meant")}   # (a guarded move whose end is contact: seated, bottomed)
    refuses = getattr(o, "expect", None) == "refuse"      # (find-fork --expect refuse: the command's refusal is the pass)
    done = run.kind("done")
    if done:
        rc = done[-1].get("rc")
        what = "%s rc %s" % (done[-1].get("command", run.what), rc)
        if refuses and rc not in (0, None):
            out.append(Check("command", True, what + " (the refusal: expected)", "rc not 0 with --expect refuse"))
        elif guarded and rc == 8:
            out.append(Check("command", True, what + " (presentation refused after the guard's stop: expected)",
                             "rc 8 with --expect trip"))
        else:
            out.append(Check("command", rc in (0, None), what, "rc 0"))
    for e in run.kind("stopped"):
        if refuses:
            out.append(Check("stopped", True, e.get("reason", "")[:200], "refusal expected (--expect refuse)"))
        elif guarded:
            out.append(Check("stopped", True, e.get("reason", "")[:200], "stop expected (--expect trip, guard stopped)"))
        else:
            out.append(Check("stopped", False, e.get("reason", "")[:200], "no stop or refusal"))
    for e in run.kind("present_refused"):
        if guarded:
            out.append(Check("presentation refused", True, e.get("why", "")[:200], "refusal expected (--expect trip)"))
        else:
            out.append(Check("presentation refused", False, e.get("why", "")[:200]))
    worst, where = None, ""
    rows = []
    for m in moves(run):
        t = telemetry(m.get("npz"))
        mm = None
        if t is not None and len(t.get("q", [])):
            mm = min(margin(q, lim) for q in t["q"])
            if worst is None or mm < worst:
                worst, where = mm, m["label"]
        over = float(m.get("seconds", 0)) - float(m.get("planned_s", 0))
        rows.append("%-30s plan %6.2f s  ran %6.2f s  %s%s" % (m["label"][:30], m.get("planned_s", 0),
                                                                m.get("seconds", 0), m.get("outcome", ""),
                                                                "  margin %.1f" % mm if mm is not None else ""))
        if m.get("outcome") != "done" and m["label"] in touched:
            out.append(Check("move " + m["label"], True, "met by touch (its datum): " + str(m.get("outcome"))[:120],
                             "a touch stops on contact"))
        elif m.get("outcome") != "done" and m["label"] in meant:
            e = meant[m["label"]]
            out.append(Check("move " + m["label"], True, "%s %.0f mm above its depth: %s" % (
                e.get("done"), 1000 * float(e.get("short_m", 0)), str(m.get("outcome"))[:100]),
                "its end by contact (within its tolerance)"))
        elif m.get("outcome") != "done" and m["label"] in stopped_labels:
            out.append(Check("move " + m["label"], True, "stopped by its guard: " + str(m.get("outcome"))[:140],
                             "stop expected (--expect trip)"))
        elif m.get("outcome") != "done":
            out.append(Check("move " + m["label"], False, str(m.get("outcome"))[:160], "done"))
        elif over > float(c["move_overrun_s"]):
            out.append(Check("move " + m["label"], False, "ran %.2f s over its plan" % over,
                             "<= %.2f s over" % float(c["move_overrun_s"])))
    for e in run.kind("at"):
        mm = margin(e["joints"], lim)
        if worst is None or mm < worst:
            worst, where = mm, "at " + str(e.get("name"))
    if worst is not None:
        out.append(Check("joint margin", worst >= float(c["margin_min_deg"]), "%.1f deg least (%s)" % (worst, where),
                         ">= %.0f deg" % float(c["margin_min_deg"])))
    fb = run.kind("retime_fallback")
    if fb or run.cfg("motion.free_space.retime.use"):
        out.append(Check("retime fallbacks", not fb, "%d (%s)" % (len(fb), ", ".join(e["label"] for e in fb)), "0"))
    for e in run.kind("contact_thresholds_not_restored"):
        out.append(Check("contact thresholds", False, "NOT restored after %s: %s" % (e.get("label"), e.get("why"))))
    run._rows = rows                               # (printed under the checks)
    return out


def step_times(run: Run) -> list[tuple[str, float]]:
    """(step, seconds to the next step or the end) from the step events, else the [step] lines of log.txt."""
    marks = [(e["name"], float(e["t"])) for e in run.kind("step")]
    if not marks:
        for line in run.log:
            m = re.match(r"(\d\d):(\d\d):(\d\d)\.(\d+)\s+\[(\w+)\]", line)
            if m:
                h, mi, s, ms, name = m.groups()
                marks.append((name, int(h) * 3600 + int(mi) * 60 + int(s) + int(ms) / 1000.0))
    ends = [float(e["t"]) for e in run.kind("done")]
    if not marks:
        return []
    out = []
    for (n, t), nxt in zip(marks, marks[1:] + [(None, None)]):
        if nxt[1] is not None:
            out.append((n, nxt[1] - t))
        elif ends and run.kind("step"):
            out.append((n, ends[-1] - t))
    return out


def timing(run: Run, c: dict) -> list[Check]:
    out = []
    budget = c.get("step_budget_s") or {}
    for n, s in step_times(run):
        b = budget.get(n)
        out.append(Check("step " + n, None if b is None else s <= float(b), "%.1f s" % s,
                         "" if b is None else "<= %.1f s" % float(b)))
    return out


# ------------------------------------------------------------------ the tests
def ev_find_fork(run: Run, c: dict, o) -> list[Check]:
    f, out = c["find_fork"], []
    op = run.json("opening.json")
    if op is None:
        return [Check("opening.json", False, "none in this run (record off, or the look never ran)")]
    if getattr(o, "expect", None) == "refuse":
        # the right result is a refusal: the finder found no opening (the fork block removed), or found it and the
        # way in refused it (turned past utensil.pick.max_turn_deg)
        stops = run.kind("stopped")
        if op.get("centre") is None:
            return [Check("finder refused", True, "%s: %s" % (op.get("finder", "sam3"), op.get("why")),
                          "a refusal (--expect refuse)")]
        if stops:
            return [Check("refused", True, "opening found, then: %s" % stops[-1].get("reason", "")[:160],
                          "a refusal (--expect refuse)")]
        return [Check("refused", False, "not refused: the opening was found at z %.3f and the command went on" %
                      op["centre"][2], "a refusal (--expect refuse)")]
    finder = op.get("finder", "sam3")
    if op.get("centre") is None:
        return [Check("opening found", False, "%s: %s" % (finder, op.get("why")))]
    cen = np.asarray(op["centre"], float)
    out.append(Check("opening found", True, "%s at (%.3f %.3f %.3f), %s" % (
        finder, *cen, "%.1f x %.1f mm, %.0f mm deep" % (1000 * op["size_m"][0], 1000 * op["size_m"][1],
                                                         1000 * op.get("depth_m", float("nan"))))))
    want, src = f.get("rim_z_m"), "find_fork.rim_z_m"
    if want is None:                                    # the table (the run's config: a touch-off) + the lip's height
        table = run.cfg("workspace.table_height_m")
        want = None if table is None else float(table) + float(f["rim_above_table_m"])
        src = "workspace.table_height_m %s + %.4f" % (table, float(f["rim_above_table_m"]))
    if want is None:
        out.append(Check("rim height", None, "z %.3f m" % cen[2], "not judged: no workspace.table_height_m in the run's "
                         "config (or set find_fork.rim_z_m)"))
    else:
        ok_z = abs(cen[2] - float(want)) <= float(f["rim_z_tol_m"])
        out.append(Check("rim height", ok_z, "z %.3f m (%+.0f mm)" % (cen[2], 1000 * (cen[2] - float(want))),
                         "%.3f +- %.3f (%s)%s" % (float(want), float(f["rim_z_tol_m"]), src, "" if ok_z else
                                                 "; holder on shims? --with find_fork.rim_above_table_m=%.3f"
                                                 % (cen[2] - float(want) + float(f["rim_above_table_m"])))))
    d = float(np.hypot(*(cen[:2] - np.asarray(f["mark_xy_m"], float))))
    out.append(Check("centre to mark", d <= float(f["mark_tol_m"]), "%.0f mm" % (1000 * d),
                     "<= %.0f mm of (%.3f, %.3f)" % (1000 * float(f["mark_tol_m"]), *f["mark_xy_m"])))
    if finder == "blue":
        out.append(Check("blue confidence", op.get("confidence", 0) >= float(f["min_confidence"]),
                         "%.2f, %.2f mm rms off the CAD, support %.2f" % (op.get("confidence", 0), op.get("rms_mm") or
                                                                          float("nan"), op.get("support", 0)),
                         ">= %.2f" % float(f["min_confidence"])))
        hd, hs = op.get("height_depth_m"), op.get("height_size_m")
        if hd is not None and hs is not None:
            out.append(Check("height by depth vs size", abs(hd - hs) * 1000 <= float(f["height_agree_mm"]),
                             "%.1f vs %.1f mm (%s used)" % (1000 * hd, 1000 * hs, op.get("height_from")),
                             "within %.0f mm" % float(f["height_agree_mm"])))
        else:
            out.append(Check("height by depth vs size", None, "by %s only (depth %s, size %s)" % (
                op.get("height_from"), hd, hs)))
    else:
        out.append(Check("sam3", None, "score %s (%s), rim %s points" % (op.get("score"), op.get("label"),
                                                                       op.get("rim_points"))))
    if o.compare:
        other = None
        for p in reversed(all_runs(run.dir.parent)):
            if p == run.dir or p.name[16:] not in WHAT["find-fork"]:
                continue
            j = Run.load(p).json("opening.json")
            if j and j.get("centre") is not None and j.get("finder", "sam3") != finder:
                other = (p.name, j)
                break
        if other is None:
            out.append(Check("compare", None, "no earlier find-fork with the other finder"))
        else:
            oc = np.asarray(other[1]["centre"], float)
            dmm = 1000 * float(np.linalg.norm(oc[:2] - cen[:2]))
            ya = _yaw(op.get("long_axis")) - _yaw(other[1].get("long_axis"))
            ya = abs((ya + 90) % 180 - 90)
            out.append(Check("vs " + other[1].get("finder", "sam3"), dmm <= float(f["compare_mm"]) and
                             ya <= float(f["compare_deg"]), "%.1f mm across, %.1f deg, dz %.1f mm (%s)" % (
                                 dmm, ya, 1000 * (cen[2] - oc[2]), other[0]),
                             "<= %.1f mm, %.0f deg" % (float(f["compare_mm"]), float(f["compare_deg"]))))
    return out


def _yaw(a) -> float:
    return math.degrees(math.atan2(a[1], a[0])) if a else float("nan")


def ev_pick_fork(run: Run, c: dict, o) -> list[Check]:
    p, out = c["pick_fork"], []
    if run.files("opening.json"):
        out += [x for x in ev_find_fork(run, c, o) if x.name in ("opening found", "rim height")]
    st = dict(step_times(run))
    marks = [(e["name"], float(e["t"])) for e in run.kind("step")] or None
    wi = run.kind("way_in")
    for e in wi:
        out.append(Check("way in", None, "%s: seed %s, %s of %s tried, margin %s deg" % (
            e.get("search"), e.get("seed"), e.get("tried"), e.get("of", "?"), e.get("margin_deg"))))
    if "find" in st:
        q = bool(run.cfg("utensil.pick.quick_way_in"))
        out.append(Check("find -> grasp", (st["find"] <= float(p["find_to_grasp_max_s"])) if q else None,
                         "%.1f s%s" % (st["find"], "" if marks else " (from the log)"),
                         "<= %.1f s (quick_way_in)" % float(p["find_to_grasp_max_s"]) if q else "quick_way_in off"))
    lift = [m for m in moves(run) if m["label"] == "lift the fork"]
    for m in lift:
        t = telemetry(m.get("npz"))
        if t is not None and len(t.get("q", [])):
            j6 = float(t["q"][-1][5])
            lo = float(p["j6_lift_max_deg"] if "j6_lift_max_deg" in p else p["j6_lift_min_deg"])   # (the old name: a site's)
            lim6 = float(c["joint_limits_deg"][6])
            out.append(Check("J6 at the lift's top", j6 >= lo, "%.1f deg (%s), %.1f deg short of its limit (-%.2f)" % (
                j6, m["label"], j6 + lim6, lim6),
                "J6 -%.0f deg or higher (less negative); its limit is -%.2f, so at least %.2f deg of margin" % (
                    -lo, lim6, lim6 + lo)))
    if not lift and "lift" in st:
        out.append(Check("J6 at the lift's top", None, "no lift telemetry in this run"))
    if run.kind("fork_picked_up"):
        out.append(Check("picked up", True, "fork_picked_up"))
        clear = yesno("the fork came clear of the holder? y/n", o.answers.get("clear"), o.ask)
        if clear:
            out.append(Check("fork clear of the holder", clear.startswith("y"), clear, "y (by eye)"))
    return out


def ev_put_fork(run: Run, c: dict, o) -> list[Check]:
    p, out = c["put_fork"], []
    for e in run.kind("fork_way_back"):
        out.append(Check("way back", None, "%s%s" % (e.get("route"), (": " + e["why"]) if e.get("why") else "")))
        lab = e.get("label", "")
        mine = [m for m in moves(run) if m["label"] in (lab, "settle " + lab, "onto " + lab)]
        t = telemetry(mine[-1].get("npz")) if mine else None
        if t is not None and "cmd_q" in t and len(t.get("q", [])):
            d = float(np.max(np.abs(_fold(np.asarray(t["q"][-1]) - t["cmd_q"][-1]))))
            out.append(Check("ends on its goal", d <= float(p["end_within_deg"]), "%.2f deg (%s)" % (d, mine[-1]["label"]),
                             "<= %.1f deg" % float(p["end_within_deg"])))
    rim = run.json("rim.json")
    if rim is not None:
        if rim.get("centre") is None and rim.get("centre_base") is None:
            out.append(Check("empty holder's lip", False, str(rim.get("why"))))
        else:
            rows = max((cpx[1] for cpx in rim.get("corners_px") or []), default=None)
            out.append(Check("empty holder's lip", True, "confidence %.2f, %.2f mm rms, by %s" % (
                rim.get("confidence", 0), rim.get("rms_mm") or float("nan"), rim.get("height_from"))))
            if rows is not None:
                out.append(Check("lip above the held block", rows < float(p["rim_rows_max"]), "lowest row %.0f" % rows,
                                 "< %.0f" % float(p["rim_rows_max"])))
    if run.kind("fork_put_down"):
        out.append(Check("seated", True, "fork_put_down"))
    elif run.kind("done") and not run.kind("stopped"):
        out.append(Check("seated", None, "this run stopped before the release (--stop-after)"))
    return out


def force_traces(run: Run) -> list[tuple[str, dict]]:
    out = []
    for p in run.files("*_force_*.npz"):
        t = telemetry(p)
        if t is not None and "trace" in t:
            out.append((p.name.split("_force_", 1)[1][:-4], t))
    return out


def rest_noise(label: str, F, t, f: dict, o) -> Check:
    """Noise at rest: the standard deviation of each force axis over the trace (the arm still, holding the fork or cup),
    the largest of the three, at most force.rest_std_n over force.rest_window_s. Judged only on a trace given as
    recorded at rest (--rest) and that long: a trace of a move is not noise, and no run record keeps the readings of
    the zero."""
    name, want = "rest noise (std) " + label, float(f["rest_window_s"])
    crit = "std <= %.2f N over %.0f s (force.rest_std_n)" % (float(f["rest_std_n"]), want)
    if not o.rest:
        return Check(name, None, "not judged: this trace is of a move; --rest for one recorded with the arm still", crit)
    span = float(t[-1] - t[0]) if len(t) else 0.0
    if span < want:
        return Check(name, None, "not judged: %.1f s recorded at rest, need %.0f s" % (span, want), crit)
    sd = np.asarray(F, float).std(axis=0)
    return Check(name, float(sd.max()) <= float(f["rest_std_n"]), "std %.3f N (x %.3f, y %.3f, z %.3f) over %.1f s" % (
        float(sd.max()), *sd, span), crit)


def stopped_at(run: Run, label: str, onset: float) -> dict | None:
    """The move a guard stopped (its arm telemetry: t0, t, tool, stop_t, stop_tool -- recorded since the touch
    primitive), the one under the same label running at the onset (absolute s)."""
    for p in run.files("*_arm_%s.npz" % label):
        a = telemetry(p)
        if a is not None and {"t0", "stop_t", "stop_tool", "tool"} <= set(a) and len(a["t"]) \
                and float(a["t0"]) <= onset <= float(a["stop_t"]):
            return a
    return None


def stop_checks(run: Run, label: str, t: dict, f: dict) -> list[Check]:
    """A guard's stop: from the onset (the first reading over its limit, its arrival) to the arm at rest -- the
    latency (the observer's own ~25 ms lag before the reading not in it), and how far the tool went on along the way
    (overtravel; judged at a touch's speed only, under force.touch_speed_max_mps: it scales with the speed)."""
    onset = float(t.get("onset_t", np.nan))
    if not np.isfinite(onset):
        return []
    a = stopped_at(run, label, onset)
    if a is None:
        return [Check("stop " + label, None, "no arm telemetry with its stop (record from before the touch primitive?)")]
    ts, tool = np.asarray(a["t"], float) + float(a["t0"]), np.asarray(a["tool"], float)
    at = np.array([np.interp(onset, ts, tool[:, k]) for k in range(3)])
    ax = np.asarray(t.get("axis", np.zeros(3)), float)
    way = ax if np.linalg.norm(ax) > 0 else (tool[-1] - tool[0]) / max(1e-9, float(np.linalg.norm(tool[-1] - tool[0])))
    over = float((np.asarray(a["stop_tool"], float) - at) @ way)
    lat = float(a["stop_t"]) - onset
    ct, cp = np.asarray(a["cmd_t"], float), np.asarray(a.get("cmd_tool", tool), float)   # (the speed sent there)
    k = int(np.clip(np.searchsorted(ct, onset - float(a["t0"])), 1, len(ct) - 1))
    v = float(np.linalg.norm(cp[k] - cp[k - 1]) / max(1e-6, ct[k] - ct[k - 1])) if len(cp) == len(ct) else math.nan
    slow = v <= float(f["touch_speed_max_mps"])
    return [Check("latency " + label, lat <= float(f["latency_max_s"]), "%.0f ms from the onset to the arm at rest"
                  % (1000 * lat), "<= %.0f ms (force.latency_max_s)" % (1000 * float(f["latency_max_s"]))),
            Check("overtravel " + label, (over <= float(f["overtravel_max_mm"]) / 1000) if slow else None,
                  "%.1f mm on along the way after the onset, at %.0f mm/s" % (1000 * over, 1000 * v),
                  ("<= %.1f mm (force.overtravel_max_mm)" % float(f["overtravel_max_mm"])) if slow else
                  "not judged over %.0f mm/s (force.touch_speed_max_mps)" % (1000 * float(f["touch_speed_max_mps"])))]


def ev_touch(run: Run, c: dict, o) -> list[Check]:
    """force.touch's moves in this run (rammp touch-table, the fork's floor, the cup's bar and set-down): each met where
    (the datum: the tip where the force first rose), how far on it went and how soon the arm was at rest (stop_checks);
    for rammp touch-table, the datum's spread over the latest runs of it (up to 5, this one the last) at most
    force.touch_repeat_mm -- judged from 3."""
    f, out = c["force"], []
    ev = run.kind("touch")
    if not ev:
        return [Check("touch", False, "no touch in this run (record off, or no touch switch on)")]
    traces = dict(force_traces(run))
    for e in ev:
        key = "".join(ch if ch.isalnum() else "_" for ch in e["label"])[:40]
        clear = e.get("expect") == "nothing"      # (a pass-through: min_travel_m past its end, any contact early)
        if e.get("met") is None:
            out.append(Check("touch " + e["label"], clear, "nothing met in %.0f mm%s" % (
                1000 * e["travelled_m"], " (a pass-through: none meant)" if clear else ""),
                "nothing met (its min_travel past its end)" if clear else "met"))
            continue
        early = e.get("min_travel_m") is not None and e["travelled_m"] < float(e["min_travel_m"])
        out.append(Check("touch " + e["label"], e["met"] in ("along", "torque") and not early and not clear,
                         "met %s at tip z %.4f, %.1f mm along; %.1f mm on, %.0f ms to rest%s" % (
                             e["met"], e["tip_at"][2], 1000 * e["travelled_m"], 1000 * e["overtravel_m"],
                             1000 * e["latency_s"], "; EARLY: a pass-through meant to meet nothing" if clear else
                             "; EARLY: before %.0f mm" % (1000 * float(e["min_travel_m"])) if early else ""),
                         "nothing met (a pass-through)" if clear else "along the way, past its min_travel"))
        if key in traces:
            out += stop_checks(run, key, traces[key], f)
    if run.what.endswith("touch-table"):
        zs = []
        for p in [q for q in all_runs(run.dir.parent) if q.name.endswith("_touch-table") and q.name <= run.dir.name][-5:]:
            got = [e for e in Run.load(p).kind("touch") if e.get("met") in ("along", "torque")]
            if got:
                zs.append(float(got[-1]["tip_at"][2]))
        spread = 1000 * (max(zs) - min(zs)) if zs else 0.0
        out.append(Check("repeatability", spread <= float(f["touch_repeat_mm"]) if len(zs) >= 3 else None,
                         "%d touches, the datum's z spread %.2f mm (std %.2f)" % (len(zs), spread,
                                                                                 1000 * float(np.std(zs or [0]))),
                         "<= %.1f mm over 3-5 touches (force.touch_repeat_mm)" % float(f["touch_repeat_mm"])))
    return out


GUARDS = ("force.stand.use", "force.plunge.use", "delivery.guard_approach", "delivery.guard_back_off",
          "drinking.set_down.use", "drinking.delivery.guard_approach", "drinking.delivery.guard_back_off",
          "acquisition.plunge.impedance.use")


def why_no_trace(run: Run) -> str:
    """Which switch kept a guarded move from recording: the record, or every guard off (force.moving.use only changes
    how the guards judge -- it needs one of them on)."""
    if run.config and not run.cfg("record.enabled"):
        return "record.enabled is off in its config (rammp kit apply record-on)"
    on = [k for k in GUARDS if run.cfg(k)]
    if run.config and not on:
        return "every force guard is off in its config (%s)%s -- force-stand turns the stand's on" % (
            ", ".join(GUARDS), "; force.moving.use is on, but it only changes how a guard judges"
            if run.cfg("force.moving.use") else "")
    return "the guards on (%s) made no guarded move in this command" % ", ".join(on) if on else \
        "record off, or no force switch on (no config.yaml in the run)"


def ev_force(run: Run, c: dict, o) -> list[Check]:
    f, out = c["force"], []
    stops = run.kind("force_stop")
    traces = force_traces(run)
    if not traces and not stops:
        return [Check("guarded moves", False, "no force trace in this run: %s" % why_no_trace(run))]
    for label, t in traces:
        tr = np.asarray(t["trace"], float)
        F = tr[:, 1:4]
        mag = np.linalg.norm(F, axis=1)
        lims = list(t.get("limits", [np.nan] * 3))
        ax = np.asarray(t.get("axis", np.zeros(3)), float)
        txt = "peak %.2f N" % mag.max()
        if np.linalg.norm(ax) > 0:
            along = -(F @ ax)
            across = np.linalg.norm(F - np.outer(F @ ax, ax), axis=1)
            txt += ", back along %.2f, across %.2f N" % (along.max(), across.max())
        if "base" in t:                       # (the mean of the zero's readings: an offset, neither noise nor a peak)
            b = float(np.linalg.norm(np.asarray(t["base"])[:3]))
            # (printed, not judged: the guard subtracts it, or with a baseline_s ignores it; Snorlax 12-04 read 0.9-5.7
            # N on its stand moves with nothing touching, the twin 3.6 with the block held: no level tells a fault)
            out.append(Check("zero offset " + label, None,
                             "%.2f N: the mean of the readings before the move (offset, not noise)%s" % (
                                 b, "; over %.1f N (force.bias_max_n): the estimate's standing bias, or something "
                                    "touching at the start" % float(f["bias_max_n"]) if b > float(f["bias_max_n"]) else ""),
                             "printed only"))
        out.append(rest_noise(label, F, tr[:, 0], f, o))
        tripped = [s for s in stops if "".join(ch if ch.isalnum() else "_" for ch in s["label"])[:40] == label]
        lim = min([v for v in lims if np.isfinite(v)], default=None)
        txt += ", %d readings over %.1f s, limit %s" % (len(tr), tr[-1, 0] - tr[0, 0] if len(tr) else 0,
                                                       "%.1f N" % lim if lim is not None else "?")
        if tripped:
            txt += "; STOPPED: %s" % tripped[-1]["felt"].get("kind")
        mine = [e for e in run.kind("stop_meant") if "".join(ch if ch.isalnum() else "_" for ch in e["label"])[:40] == label]
        if mine and np.linalg.norm(ax) > 0:   # (seated, bottomed: the stop is the move's end -- judged by its peak)
            pk = float(along.max())
            out.append(Check(label, pk <= float(f["end_contact_max_n"]), txt + "; %s" % mine[-1].get("done"),
                             "the end by contact: back along <= %.1f N (force.end_contact_max_n)"
                             % float(f["end_contact_max_n"])))
        elif o.expect == "clear":
            ok = not tripped and (lim is None or mag.max() <= float(f["clear_headroom"]) * lim)
            out.append(Check(label, ok, txt, "no stop, peak <= %.0f%% of the limit" % (100 * float(f["clear_headroom"]))))
        elif o.expect == "trip":
            out.append(Check(label, bool(tripped), txt, "stopped on contact"))
        else:
            out.append(Check(label, None, txt))
        if len(tr) > 10:
            drift = float(np.linalg.norm(F[-5:].mean(0) - F[:5].mean(0)))
            out.append(Check("drift " + label, None, "%.2f N from start to end of the move" % drift))
        out += stop_checks(run, label, t, f)
    if o.expect == "trip":
        g = number("the force gauge's reading at the stop (N)", o.gauge, o.ask)
        if g is not None:
            lim = min((v for _, t in traces for v in t.get("limits", []) if np.isfinite(v)), default=None)
            if lim is not None:
                out.append(Check("gauge at the stop", g <= lim + float(f["gauge_over_limit_n"]), "%.1f N" % g,
                                 "<= limit %.1f + %.1f N" % (lim, float(f["gauge_over_limit_n"]))))
            o.given["gauge_n"] = g
    return out


def ev_hold(run: Run, c: dict, o) -> list[Check]:
    h, out = c["hold"], []
    ev = run.kind("hold")
    if not ev:
        return [Check("hold", False, "no hold in this run (delivery.hold.use off, or refused)")] + \
               [Check("stopped", False, e["reason"]) for e in run.kind("stopped")]
    off = max(abs(v) for v in ev[-1].get("offset_deg", [0]))
    out.append(Check("spring offset", off <= float(h["offset_max_deg"]), "%.2f deg" % off,
                     "<= %.1f deg" % float(h["offset_max_deg"])))
    t = telemetry((run.files("*_hold.npz") or [None])[-1])
    peak = float(t["peak_m"]) if t is not None and "peak_m" in t else None
    if peak is not None:
        out.append(Check("pushed", None, "%.0f mm at most" % (1000 * peak)))
    for e in run.kind("hold_limit"):
        out.append(Check("hold ended", None, "pushed %.0f mm: position control, retracted" % (1000 * e["displacement_m"])))
    g = number("the gauge's push at the fork's tip (N)", o.gauge, o.ask)
    if g is not None and peak:
        k = g / (1000 * peak)
        lo, hi = (float(v) for v in h["stiffness_n_per_mm"])
        out.append(Check("stiffness", lo <= k <= hi, "%.3f N/mm (%.1f N over %.0f mm)" % (k, g, 1000 * peak),
                         "%.2f .. %.2f N/mm" % (lo, hi)))
        o.given["gauge_n"] = g
    return out


def _fold(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def tracking(t: dict, lag_max: float) -> tuple[float, float] | None:
    """(worst joint error deg after the best time shift, that shift s) of a move's telemetry against what was sent."""
    if t is None or "cmd_q" not in t or len(t.get("q", [])) < 3:
        return None
    tt, q, ct, cq = (np.asarray(t[k], float) for k in ("t", "q", "cmd_t", "cmd_q"))
    q, cq = (np.degrees(np.unwrap(np.radians(a), axis=0)) for a in (q, cq))   # (a joint across +-180: continuous)
    if len(tt) and ct[-1] > 0 and tt[-1] < 0.5 * ct[-1]:     # (an arm faster than real time: the offline fake's
        tt = tt * ct[-1] / max(tt[-1], 1e-6)                  # telemetry put on the plan's clock)
    best = None
    for lag in np.arange(0.0, lag_max + 1e-9, 0.01):
        ref = np.stack([np.interp(tt - lag, ct, cq[:, j]) for j in range(cq.shape[1])], axis=1)
        e = float(np.max(np.abs(_fold(q - ref))))
        if best is None or e < best[0]:
            best = (e, float(lag))
    return best


def ev_retime(run: Run, c: dict, o) -> list[Check]:
    r, out = c["retime"], []
    rt = {e["label"]: e for e in run.kind("retimed")}
    if not rt:
        out.append(Check("re-timed moves", None if not run.cfg("motion.free_space.retime.use") else False,
                         "none in this run%s" % ("" if run.cfg("motion.free_space.retime.use") else
                                                 " (motion.free_space.retime.use off)")))
    for m in moves(run):
        e = rt.get(m["label"])
        if e is None:                              # (not a re-timed path: a guarded straight move, a settle -- not this
            continue                               # test's; a guard ends those early by design)
        tr = tracking(telemetry(m.get("npz")), float(r["lag_max_s"]))
        txt = "plan %.2f s, ran %.2f s" % (m.get("planned_s", 0), m.get("seconds", 0))
        if e is not None:
            txt += ", re-timed from %s s%s" % (e.get("before_s"), " carrying" if e.get("carrying") else "")
        if tr is not None:
            txt += ", tracking %.2f deg at %.2f s lag" % tr
            out.append(Check(m["label"], tr[0] <= float(r["track_max_deg"]) and m.get("outcome") == "done", txt,
                             "<= %.1f deg, done" % float(r["track_max_deg"])))
        else:
            out.append(Check(m["label"], None if m.get("outcome") == "done" else False, txt + " (no sent path kept)"))
    if any(e.get("carrying") for e in rt.values()):
        s = yesno("the piece / the drink stayed put on the carrying moves? y / slid / fell / spilled", o.answers.get("slip"),
                  o.ask)
        if s:
            out.append(Check("food stayed on", s.startswith("y"), s, "y (by eye); else rammp kit calc carry-caps"))
            o.given["slip"] = s
    return out


def ev_swing(run: Run, c: dict, o) -> list[Check]:
    s, out = c["swing"], []
    goals = run.kind("swing_goal")
    for e in goals:
        out.append(Check("swing goal", None, "%s%s" % (e.get("goal"), (": " + e["why"]) if e.get("why") else
                                                       " (margin %s deg)" % e.get("margin_deg"))))
    if run.cfg("delivery.swing_to_joints.use") and not goals:
        out.append(Check("swing goal", False, "swing_to_joints on but no swing_goal event"))
    for m in moves(run):
        if m["label"].startswith("swing"):
            t = telemetry(m.get("npz"))
            if t is not None and "cmd_q" in t and len(t.get("q", [])):
                d = float(np.max(np.abs(_fold(np.asarray(t["q"][-1]) - t["cmd_q"][-1]))))
                judge = bool(goals) and goals[-1].get("goal") == "joints"
                out.append(Check("swing ends on its goal", (d <= float(s["end_within_deg"])) if judge else None,
                                 "%.2f deg off the path's end" % d, "<= %.1f deg" % float(s["end_within_deg"])))
    faces = [json.loads(p.read_text()) for p in run.files("face_*.json")]
    if faces:
        found = [f for f in faces if f.get("mouth") is not None]
        out.append(Check("face from the look", bool(found), "%d of %d looks found the mouth" % (len(found), len(faces)),
                         "found"))
    return out


def ev_bite(run: Run, c: dict, o) -> list[Check]:
    out = []
    for e in run.kind("perceived"):
        out.append(Check("perceived", None, "%s piece(s)%s" % (e.get("pieces"), " (fake)" if e.get("fake") else "")))
    out += ev_swing(run, c, o)
    ap = run.kind("approach_goal")
    if ap:
        out.append(Check("approach", True, "%.0f mm to go, turned %.0f deg" % (1000 * ap[-1].get("distance_m", 0),
                                                                              ap[-1].get("yaw_deg", 0))))
    for e in run.kind("bite_done"):
        out.append(Check("bite", True, "bite %s in %.0f s" % (e.get("n"), e.get("seconds", 0))))
    if run.kind("force_stop") or force_traces(run):
        out += ev_force(run, c, o)
    if run.kind("hold"):
        out += ev_hold(run, c, o)
    return out


def ev_overlook(run: Run, c: dict, o) -> list[Check]:
    out = []
    for k in ("located", "refined", "bowl_from_reading"):
        for e in run.kind(k):
            out.append(Check("bowl " + k, None, json.dumps({x: e[x] for x in e if x not in ("t", "kind")},
                                                          default=str)[:160]))
    pc = run.kind("perceived")
    # perceive's NoTarget (no piece kept) leaves no perceived event: its marker file, and its reason in log.txt
    none = [p.name for p in run.files("no_food") + run.files("food_left")]
    if pc:
        out.append(Check("food found", (pc[-1].get("pieces") or 0) > 0, "%s piece(s)" % pc[-1].get("pieces"), "> 0"))
    elif none:
        why = [re.sub(r"^[\d:.]+\s+", "", ln) for ln in run.log
               if "no food in the bowl" in ln or "no piece is pickable" in ln]
        out.append(Check("food found", False, "0 pieces kept: %s" % (why[-1] if why else none[-1]), "> 0"))
    elif not out:
        out.append(Check("bowl", False, "no located / refined / perceived event in this run"))
    fb = run.kind("food_boxes")
    if fb:
        e, side = fb[0], [float(s) for s in fb[0].get("kept_side_px", [])]
        out.append(Check("food boxes", None, "%s of %s detection(s) under %s px (the size filter)%s" % (
            e.get("too_small"), e.get("detections"), e.get("min_box_side_px"),
            "; kept boxes' short side %.0f-%.0f px" % (min(side), max(side)) if side else "; none kept")))
    if pc or none:
        a = o.answers.get("pieces")
        placed = number("how many pieces were placed in the bowl?", None if a is None else float(a), o.ask)
        if placed is not None:
            kept = (pc[0].get("pieces") or 0) if pc else 0
            off = int(c.get("overlook", {}).get("pieces_off_max", 0))
            out.append(Check("pieces kept", abs(kept - placed) <= off, "%d kept of %d placed%s" % (
                kept, placed, " (the first of %d looks)" % len(pc) if len(pc) > 1 else ""),
                "within %d of placed" % off))
    rim = yesno("all of the bowl's rim in the wrist image? y/n", o.answers.get("rim"), o.ask)
    if rim:
        out.append(Check("rim in view", rim.startswith("y"), rim, "y (by eye: perceive/colour.jpg)"))
    return out


def cup_landing(run: Run, c: dict) -> Check:
    """The cup set down within drink.landed_within_mm of where it stood. The run keeps it only through drinking's
    set_down guard (drinking.set_down.use): its log line "the cup landed N mm above where it stood", or its stop
    "N mm above where it stood" when higher than its own landed_within_m. Without the guard the cup is lowered to where
    it stood without being felt, so nothing records where it landed."""
    name, lim = "cup landing", float(c.get("drink", {}).get("landed_within_mm", 15.0))
    crit = "<= %.0f mm above where it stood" % lim
    lowered = [m for m in moves(run) if m["label"] == "set the cup down"]
    if not lowered:
        return Check(name, None, "not judged: no 'set the cup down' move in this run (no put-down, or it stopped before)")
    if not run.cfg("drinking.set_down.use") and not run.cfg("drinking.set_down.touch"):
        return Check(name, None, "not judged: drinking.set_down.use and .touch are off, so where the cup landed is not measured "
                     "(rammp kit apply drink-set-down)")
    mm = None
    text = "\n".join(run.log + [str(e.get("reason", "")) for e in run.kind("stopped")] +
                     [str(m.get("outcome", "")) for m in lowered])
    if run.cfg("drinking.set_down.touch"):              # (by touch: against where the cup's measured hang puts it)
        got = re.findall(r"the cup landed (-?\d+) mm from where its hang puts it", text)
        crit = "within %.0f mm of where its hang puts it" % lim
        if not got:
            return Check(name, False if run.kind("stopped") else None, "no landing in the log (%s)" % (
                str(lowered[-1].get("outcome"))[:80]), crit)
        return Check(name, abs(float(got[-1])) <= lim, "%s mm from where its hang puts it" % got[-1], crit)
    for pat in (r"the cup landed (\d+) mm above where it stood", r"(\d+) mm above where it stood"):
        got = re.findall(pat, text)
        if got:
            mm = float(got[-1])
            break
    if mm is None:
        if lowered[-1].get("outcome") == "done":
            return Check(name, True, "set down at where it stood (the guard felt no table above it)", crit)
        return Check(name, None, "not judged: the move ended '%s' with no landing height in the log" % (
            str(lowered[-1].get("outcome"))[:80]))
    return Check(name, mm <= lim, "%.0f mm above where it stood" % mm, crit)


def handle_checks(run: Run, c: dict, h: dict) -> list[Check]:
    """The found handle (handle.json, and the opening's line in log.txt) against drink's criteria: its depth points,
    its face's tilt (as the engine logs it), its centre's height against the cup's measured one, its opening."""
    k, hd = c.get("drink", {}), h["handle"]
    out = [Check("handle points", int(hd.get("points", 0)) >= int(k["handle_points_min"]), "%d kept" % hd.get("points", 0),
                 ">= %d" % int(k["handle_points_min"]))]
    R = np.asarray(hd.get("R", []), float)
    if R.shape == (3, 3):
        tilt = float(np.degrees(np.arcsin(min(1.0, abs(R[2, 2])))))
        out.append(Check("handle face tilt", tilt <= float(k["handle_tilt_max_deg"]), "%.1f deg off vertical" % tilt,
                         "<= %.0f deg" % float(k["handle_tilt_max_deg"])))
    table = run.cfg("drinking.table.height_m")
    table = run.cfg("workspace.table_height_m") if table is None else table
    above = run.cfg("drinking.mug.handle_centre_above_bottom_m")
    tol = float(k["handle_height_tol_mm"])
    if table is None or above is None:
        out.append(Check("handle height", None, "not judged: %s not set in this run's config" % (
            "drinking.mug.handle_centre_above_bottom_m" if above is None else "the table's height")))
    else:
        err = 1000 * (float(hd["p"][2]) - float(table) - float(above))
        out.append(Check("handle height", abs(err) <= tol, "%+.0f mm (z %.3f, expected %.3f = table %.3f + %.3f)" % (
            err, hd["p"][2], float(table) + float(above), float(table), float(above)), "within %.0f mm" % tol))
    got = re.findall(r"the handle's opening (\d+) x (\d+) mm", "\n".join(run.log))
    if got:
        out.append(Check("handle opening", True, "%s x %s mm (high x across)" % got[-1], "found"))
    else:
        out.append(Check("handle opening", False if k.get("handle_opening", True) else None,
                         "none found: the fingers aim at the outline's centre", "found"))
    return out


def handle_finds(dirs) -> list[dict]:
    """Every handle the cup's finder saved (handle.json: drinking's find, in a pick or a find-handle), in time order,
    across the run folders dirs: {run, p, yaw_deg (the way its face looks, round from x)}."""
    out = []
    for d in dirs:
        for f in sorted(Path(d).rglob("handle.json")):
            try:
                h = json.loads(f.read_text()).get("handle")
            except (OSError, ValueError):
                continue
            if h:
                R = np.asarray(h["R"], float)
                out.append(dict(run=Path(d).name, file=str(f), p=np.asarray(h["p"], float),
                                yaw_deg=math.degrees(math.atan2(R[1, 2], R[0, 2]))))
    return out


def walk(a: dict, b: dict) -> tuple[np.ndarray, float]:
    """How far the cup walked from find a to find b: (its handle's move on the table, m [x, y]; its turn, deg)."""
    return (b["p"] - a["p"])[:2], (b["yaw_deg"] - a["yaw_deg"] + 180.0) % 360.0 - 180.0


def walk_checks(run: Run) -> list[Check]:
    """The cup's walk per cycle (feeding #17's twin: 15-30 mm and 14-16 deg, the same way each time), wherever two
    finds follow each other: this run's, or this run's first after the previous drinking run's last."""
    mine = handle_finds([run.dir])
    if not mine:
        return []
    before = [d for d in all_runs(run.dir.parent) if d.name < run.dir.name and d.name[16:].startswith("drink_")]
    prev = handle_finds(before[-1:]) if len(mine) < 2 else []
    seq = prev[-1:] + mine
    out = []
    for a, b in zip(seq, seq[1:]):
        dxy, dyaw = walk(a, b)
        out.append(Check("cup walk", None, "%s -> %s: the handle %.0f mm (%+.0f, %+.0f), turned %+.1f deg" % (
            a["run"][9:15], b["run"][9:15], 1000 * np.linalg.norm(dxy), *(1000 * dxy), dyaw)))
    return out


def ev_drink(run: Run, c: dict, o) -> list[Check]:
    out = walk_checks(run)
    h = run.json("handle.json")
    if h is not None:
        out.append(Check("handle found", h.get("handle") is not None, str(h.get("why") or "found")))
        if h.get("handle") is not None:
            out += handle_checks(run, c, h)
    for k in ("picked_up", "sip", "put_down"):
        for e in run.kind(k):
            out.append(Check(k, True, json.dumps({x: e[x] for x in e if x not in ("t", "kind", "handle")},
                                                 default=str)[:120]))
    out.append(cup_landing(run, c))
    for e in run.kind("release_check"):                 # (drinking.release_check: the cup left the fingers)
        out.append(Check("cup let go", bool(e.get("ok")), "%.1f N from the empty fingers' reading in front of the "
                         "handle" % float(e.get("diff_n", float("nan"))), "<= %.1f N" % float(e.get("max_n", 1.0))))
    if run.kind("put_down") and not run.kind("release_check"):
        out.append(Check("cup let go", None, "not judged: drinking.release_check off (put_down reports the gripper "
                         "closed, not the cup off the fingers)"))
    if force_traces(run) or run.kind("force_stop"):
        out += ev_force(run, c, o)
    for q, key in (("the cup stayed level, nothing spilled? y/n", "spill"), ("the straw reached the mouth? y/n", "straw")):
        a = yesno(q, o.answers.get(key), o.ask)
        if a:
            out.append(Check(key, a.startswith("y"), a, "y (by eye)"))
    return out


def ev_poses(run: Run, c: dict, o) -> list[Check]:
    lim = {int(k): float(v) for k, v in c["joint_limits_deg"].items()}
    out = []
    for e in run.kind("at"):
        out.append(Check("at " + str(e.get("name")), margin(e["joints"], lim) >= float(c["margin_min_deg"]),
                         "margin %.1f deg, joints %s" % (margin(e["joints"], lim), [round(v, 1) for v in e["joints"]]),
                         ">= %.0f" % float(c["margin_min_deg"])))
    return out


EVALS = {"find-fork": ev_find_fork, "pick-fork": ev_pick_fork, "put-fork": ev_put_fork, "force": ev_force,
         "touch": ev_touch,
         "hold": ev_hold, "retime": ev_retime, "swing": ev_swing, "bite": ev_bite, "overlook": ev_overlook,
         "drink": ev_drink, "poses": ev_poses, "general": lambda run, c, o: []}


def evaluate(run_dir: Path, test: str | None = None, withs=(), expect=None, gauge=None, compare=False, answers=None,
             ask=False, rest=False) -> tuple[str, list[Check], Run]:
    run = Run.load(run_dir)
    test = test or AUTO.get(run.what, "general")
    c = criteria(list(withs), run)
    o = argparse.Namespace(expect=expect, gauge=gauge, compare=compare, answers=dict(answers or {}), ask=ask, given={},
                           rest=rest)
    checks = EVALS[test](run, c, o) + general(run, c, o) + timing(run, c)
    run._given = o.given
    return test, checks, run


def verdict(checks: list[Check]) -> bool:
    judged = [x for x in checks if x.ok is not None]
    return bool(judged) and all(x.ok for x in judged)


def report(test: str, checks: list[Check], run: Run) -> str:
    s = run.session
    lines = ["== rammp kit eval %s: %s (%s, %s)" % (test, run.dir.name, s.get("what", "?"), s.get("started", "?"))]
    if s.get("dev"):
        lines.append("   !! DEVELOPMENT CODE: %s" % s["dev"])
    if s.get("kit"):
        lines.append("   kit layer: %s" % ", ".join("%s=%s" % kv for kv in sorted(s["kit"].items())))
    for x in checks:
        tag = "INFO" if x.ok is None else "PASS" if x.ok else "FAIL"
        lines.append("  %-4s %-28s %s%s" % (tag, x.name[:28], x.value, "   [%s]" % x.criterion if x.criterion else ""))
    if getattr(run, "_rows", None):
        lines.append("  moves:")
        lines += ["    " + r for r in run._rows]
    lines.append("RESULT: %s" % ("PASS" if verdict(checks) else "FAIL" if any(x.ok is False for x in checks)
                                 else "NOTHING JUDGED"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rammp kit eval", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("test", nargs="?", choices=sorted(EVALS))
    ap.add_argument("--run", default=None, help="a run folder, or its name under runs_dir (default: the latest)")
    ap.add_argument("--with", dest="withs", action="append", default=[], metavar="KEY=VALUE",
                    help="a criterion for this run (e.g. find_fork.rim_z_m=0.30)")
    ap.add_argument("--expect", choices=("trip", "clear", "refuse"), default=None,
                    help="force: contact expected (trip: the guard's stop, rc 8 and refused presentation are a PASS), or "
                         "none (clear); find-fork: the finder is meant to refuse (refuse: no fork block, opening turned)")
    ap.add_argument("--rest", action="store_true", help="force: the trace was recorded with the arm still (holding the "
                    "fork or cup): judge its noise (standard deviation, over force.rest_window_s)")
    ap.add_argument("--gauge", type=float, default=None, help="force, hold: the gauge's reading (N)")
    ap.add_argument("--answer", action="append", default=[], metavar="KEY=VALUE",
                    help="an answer by eye: clear=y, slip=n, rim=y, spill=n, straw=y, pieces=N (overlook: placed)")
    ap.add_argument("--compare", action="store_true", help="find-fork: against the latest run with the other finder")
    ap.add_argument("--no-ask", action="store_true", help="never prompt")
    a = ap.parse_args(argv)
    d = pick_run(a.test, a.run)
    if d is None:
        print("no run folder (%s) -- is record.enabled on? (rammp kit apply record-on)" % (a.run or runs_dir()))
        return 2
    answers = dict(x.partition("=")[::2] for x in a.answer)
    t0 = time.time()
    test, checks, run = evaluate(d, a.test, a.withs, a.expect, a.gauge, a.compare, answers, ask=not a.no_ask,
                                   rest=a.rest)
    print(report(test, checks, run))
    print("(%.2f s)" % (time.time() - t0))
    try:
        p = d / "kit_eval.json"
        old = json.loads(p.read_text()) if p.exists() else []
        old.append(dict(t=time.strftime("%F %T"), test=test, result="PASS" if verdict(checks) else "FAIL",
                        given=run._given, answers=answers, withs=a.withs,
                        checks=[dict(name=x.name, ok=x.ok, value=x.value, criterion=x.criterion) for x in checks]))
        p.write_text(json.dumps(old, indent=1))
    except OSError:
        pass
    return 0 if verdict(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
