"""rammp kit calc -- measurements into settings, deterministic, each printed as the change it proposes and applied (into
the kit layer, revertible) only when confirmed.

    rammp kit calc look-offset --seen DX DY [--turn DEG]    the fingertips seen DX, DY mm (base frame) off the opening's
                               centre at the hover (a ruler) -> utensil.pick.look_offset_m (or blue.look_offset_m)
                               --moved DX DY instead: what `rammp move` took to centre them (mm)
    rammp kit calc touch-off [--runs A B C ...]   the closed fingertips jogged onto the table, `rammp state` at each
                               (or `rammp touch-table`, which finds the table by force and records where):
                               at the stand mark, at x 750 mm, and once with the gripper tilted (the latest `state`
                               runs by default) -> the table's height, the mount's tilt, and which tool frame the arm is
                               (0.134 m with the sensor puck, 0.120 without)
    rammp kit calc force-threshold --key KEY [--gauge N] [--margin F]   the guard's moves without contact (their force
                               traces) and the force that must stop it (a gauge) -> KEY
    rammp kit calc cup-walk [--runs A B]   the cup's handle found before a pick and after its put-down -> the
                               put-down's correction against the walk (drinking.set_down.yaw_back_deg, offset_m)
    rammp kit calc carry-caps [--slip slid|fell|none]   food seen sliding or falling on the re-timed carrying moves ->
                               lower motion.free_space.retime.carrying_dps / carrying_accel_dps2
    rammp kit replay [--run DIR] [--set KEY=YAML ...] [--rim]   the blue finder run again on a run's saved frame (its
                               colour image, colour-aligned depth and camera pose; runs recorded with this kit)

Each takes --yes to apply without asking.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

from rammp_feeding import config as C
from rammp_feeding import kit
from rammp_feeding.kit_eval import Run, all_runs, force_traces, runs_dir, telemetry

TOOL_FRAMES = {"0.134 (sensor puck)": 0.134, "0.120 (no puck)": 0.120}


def propose(sets: dict, label: str, yes: bool) -> int:
    ch = dict(set=sets, unset=[], poses={}, names=[label])
    print("  proposed:")
    ok = kit.apply_change(ch, "calc " + label, yes=yes, quiet=True)
    return 0 if ok else 1


# ------------------------------------------------------------------ look-offset
def look_offset(a) -> int:
    p = C.cfg.utensil.pick
    blue = str(p.get("finder", "sam3")) in ("blue", "blue_sam3")
    own = blue and (p.get("blue", None) or {}).get("look_offset_m", None) is not None
    key = "utensil.pick.blue.look_offset_m" if own or (blue and a.blue_own) else "utensil.pick.look_offset_m"
    cur = np.asarray((p.get("blue", {}) or {}).get("look_offset_m") if own else p.look_offset_m, float)
    if a.seen is not None:
        delta = -np.array([a.seen[0], a.seen[1], 0.0]) / 1000.0
        how = "the fingertips seen (%+.1f, %+.1f) mm off the opening's centre: the offset moves by the opposite" % tuple(a.seen)
    elif a.moved is not None:
        delta = np.array([a.moved[0], a.moved[1], 0.0]) / 1000.0
        how = "the fingers moved (%+.1f, %+.1f) mm by hand to centre them: the offset moves by that" % tuple(a.moved)
    else:
        raise SystemExit("rammp kit calc look-offset --seen DX DY (mm), or --moved DX DY")
    new = [round(float(v), 5) for v in cur + delta]
    print("  %s\n  %s: %s -> %s" % (how, key, [round(float(v), 5) for v in cur], new))
    sets = {key: new}
    if a.turn:
        t = round(float(p.get("look_turn_deg", 0.0)) + float(a.turn), 2)
        sets["utensil.pick.look_turn_deg"] = t
        print("  utensil.pick.look_turn_deg: %s -> %s" % (p.get("look_turn_deg", 0.0), t))
    if np.linalg.norm(delta) > 0.015:
        print("  !! more than 15 mm: check the wrist camera's mount (rammp calibrate-wrist) before trusting an offset")
    return propose(sets, "look-offset", a.yes)


# ------------------------------------------------------------------ touch-off
def _touch(run: Run, urdf: Path | None) -> dict | None:
    """One touch: the flange's position and the tool's z axis (base frame), and the tool frame the run used."""
    at = [e for e in run.kind("at")]
    if not at:
        return None
    e = ([a for a in at if a.get("name") == "touch"] or at)[-1]   # (rammp touch-table: where the force rose, not after)
    q = [float(v) for v in e["joints"]]
    L0 = e.get("tool_from_flange")
    if e.get("rot") is not None and L0 is not None:
        R = np.asarray(e["rot"], float)
        T = np.asarray(e["tool"], float)
        F = T - R @ np.asarray(L0, float)
    else:                                              # (a run from before the kit: the arm's model, packaged)
        from rammp_feeding.kinematics import Chain
        k = Chain((urdf or default_urdf()).read_text())
        Tf, R = k.fk(q) if hasattr(k, "fk") else (None, None)
        F = np.asarray(Tf, float) - R @ np.asarray(k.tool_from_flange_m, float)
    return dict(run=run.dir.name, q=q, F=F, z_axis=R[:, 2])


def default_urdf() -> Path:
    from rammp_feeding.certify import default_urdf as packaged
    try:
        return packaged()
    except FileNotFoundError:
        raise SystemExit("no arm model packaged: --urdf FILE") from None


def fit_touches(touches: list[dict], beyond_tool_m: float) -> dict:
    """Least squares on z_flange_i + L * zaxis_z_i = h + a * x_i (the fingertips on a plane through the touches):
    h the table at x 0, a its slope along x (the mount's tilt), L the flange to the fingertips. L only with a touch
    whose tool axis is not vertical (else it trades with h)."""
    F = np.array([t["F"] for t in touches])
    zz = np.array([t["z_axis"][2] for t in touches])
    tilt = np.degrees(np.arccos(np.clip(-zz, -1, 1)))
    out = dict(n=len(touches), tilt_deg=tilt.round(1).tolist())
    xs = F[:, 0] + np.array([t["z_axis"][0] for t in touches]) * 0.15
    if len(touches) >= 3 and np.ptp(tilt) >= 10.0:
        A = np.c_[np.ones(len(touches)), xs, -zz]
        sol, *_ = np.linalg.lstsq(A, F[:, 2], rcond=None)
        h, a, L = (float(v) for v in sol)
        res = F[:, 2] - A @ sol
        out.update(h=h, slope=a, L=L, rms_mm=float(1000 * np.sqrt(np.mean(res ** 2))), solved_L=True)
    else:
        out.update(solved_L=False)
    for name, Lt in TOOL_FRAMES.items():
        L = Lt + beyond_tool_m
        z = F[:, 2] + zz * L
        out.setdefault("z_by", {})[name] = (z.round(4).tolist())
    return out


def touch_off(a) -> int:
    runs = [Run.load(Path(r) if Path(r).is_dir() else runs_dir() / r) for r in a.runs] if a.runs else \
        [Run.load(p) for p in all_runs() if p.name.endswith(("_state", "_touch-table"))][-a.n:]
    touches = [t for t in (_touch(r, a.urdf) for r in runs) if t]
    if len(touches) < 2:
        print("  need at least 2 touches: jog the closed fingertips onto the table and run `rammp state` at each "
              "(the record on: rammp kit apply record-on)")
        return 1
    beyond = a.beyond if a.beyond is not None else 0.0
    f = fit_touches(touches, beyond)
    print("  touches (fingertips assumed %.0f mm beyond the tool frame):" % (1000 * beyond))
    for i, t in enumerate(touches):
        print("    %-28s tilt %5.1f deg  fingertip z %s" % (
            t["run"], f["tilt_deg"][i], "  ".join("%s: %.4f" % (n.split()[0], f["z_by"][n][i]) for n in TOOL_FRAMES)))
    z_target, tol = a.table, 0.010
    for n in TOOL_FRAMES:
        z = np.array(f["z_by"][n])
        ok = bool(np.all(np.abs(z - z_target) <= tol)) and float(np.ptp(z)) <= 0.008
        print("    with %-20s every touch %.3f +- %.3f and within 8 mm of each other: %s (spread %.1f mm)" % (
            n, z_target, tol, "PASS" if ok else "FAIL", 1000 * float(np.ptp(z))))
    sets = {}
    if f["solved_L"]:
        L_tool = f["L"] - beyond
        near = min(TOOL_FRAMES.items(), key=lambda kv: abs(kv[1] - L_tool))
        other = max(TOOL_FRAMES.items(), key=lambda kv: abs(kv[1] - L_tool))
        sure = abs(other[1] - L_tool) - abs(near[1] - L_tool) >= 0.006 and f["rms_mm"] <= 4.0
        tilt_deg = math.degrees(math.atan(f["slope"]))
        h_mark = f["h"] + f["slope"] * a.mark_x
        print("  fit: flange to fingertips %.4f m -> tool frame %.4f m (rms %.1f mm): %s%s" % (
            f["L"], L_tool, f["rms_mm"], near[0], "" if sure else " -- NOT SURE (residual or margin too small)"))
        print("       the table at x %.3f: z %.4f; tilting %.2f deg along x (the mount's pitch, or the table's)" % (
            a.mark_x, h_mark, tilt_deg))
        sets["workspace.table_height_m"] = round(h_mark, 4)
        if sure:
            urdf_L = float(np.linalg.norm(C.cfg.get("arm.tool_from_flange_m", None) or [0, 0, a.urdf_tool]))
            if abs(near[1] - urdf_L) > 0.004:
                sets["arm.tool_from_flange_m"] = [0.0, 0.0, near[1]]
                print("  the arm model's tool frame is %.3f m: arm.tool_from_flange_m overrides it" % urdf_L)
        if abs(tilt_deg) > 0.5:
            print("  !! %.1f deg tilt along x: check the mount (rammp-deployments' mount.yaml rpy_deg) or the table" % tilt_deg)
    else:
        z = np.array(f["z_by"][list(TOOL_FRAMES)[0]])
        print("  no tilted touch (or fewer than 3): the tool frame cannot be told from the table's height. Tilt the "
              "gripper 20-40 deg (rammp joint 6 30), touch again, rammp state, and rerun.")
        sets["workspace.table_height_m"] = round(float(np.mean(z)), 4)
    return propose(sets, "touch-off", a.yes)


# ------------------------------------------------------------------ force-threshold
GUARDS = {"delivery.approach_n": "approach", "delivery.back_off_n": "back", "delivery.bite_ee_n": "bite",
          "force.stand.along_n": "", "force.stand.across_n": "", "force.plunge.above_food_n": "plunge",
          "force.plunge.in_food_n": "plunge", "drinking.set_down.along_n": "down",
          "drinking.set_down.across_n": "down", "force.stand.lift_n": "lift", "force.touch.along_n": "",
          "drinking.touch_bar.along_n": "handle"}


def force_threshold(a) -> int:
    if a.key not in GUARDS:
        raise SystemExit("--key one of: %s" % ", ".join(GUARDS))
    pat = a.label if a.label is not None else GUARDS[a.key]
    along = a.key.endswith("along_n") or a.key in ("force.plunge.above_food_n", "force.plunge.in_food_n")
    across = a.key.endswith("across_n")
    peaks, used = [], []
    for p in all_runs()[-a.n:]:
        r = Run.load(p)
        tripped = {s["label"] for s in r.kind("force_stop")}
        for label, t in force_traces(r):
            if pat not in label or any("".join(c if c.isalnum() else "_" for c in s)[:40] == label for s in tripped):
                continue
            F = np.asarray(t["trace"], float)[:, 1:4]
            ax = np.asarray(t.get("axis", np.zeros(3)), float)
            v = (-(F @ ax) if along and np.linalg.norm(ax) else
                 np.linalg.norm(F - np.outer(F @ ax, ax), axis=1) if across and np.linalg.norm(ax) else
                 np.linalg.norm(F, axis=1))
            peaks.append(float(v.max()))
            used.append("%s/%s" % (p.name, label))
    cur = C.cfg.get(a.key, None)
    print("  %s now %s" % (a.key, cur))
    if not peaks:
        print("  no guarded move without a stop matching %r in the last %d runs: run the move with no contact first"
              % (pat, a.n))
        return 1
    noise = max(peaks)
    print("  no-contact peaks over %d move(s): max %.2f N, median %.2f N" % (len(peaks), noise, float(np.median(peaks))))
    T = max(noise * (1.0 + a.margin), noise + a.min_gap)
    print("  threshold = max(peak x (1 + %.2f), peak + %.1f N) = %.2f N" % (a.margin, a.min_gap, T))
    g = a.gauge
    if g is None and sys.stdin.isatty():
        got = input("  the force (N, a gauge) that must stop it, Enter to skip: ").strip()
        g = float(got) if got else None
    if g is not None:
        room = g / (1.0 + a.margin)
        print("  the contact %.1f N less the same margin: the threshold at most %.2f N" % (g, room))
        if T > room:
            print("  !! no threshold keeps %.0f%% from both the noise and the contact: proposing the midpoint" %
                  (100 * a.margin))
            T = (noise + g) / 2.0
    return propose({a.key: round(T, 2)}, "force-threshold", a.yes)


# ------------------------------------------------------------------ cup-walk
def cup_walk(a) -> int:
    """The cup found before a pick and again after its put-down (rammp-drink find-handle, the cup untouched in
    between): how far the cycle walked it -> drinking.set_down.yaw_back_deg and offset_m moved against it (added to
    what they are: the correction is applied to the set-down's target, so a second cycle measures what is left)."""
    from rammp_feeding.kit_eval import handle_finds, walk
    dirs = [runs_dir() / r if not Path(r).is_dir() else Path(r) for r in a.runs] if a.runs else \
        [p for p in all_runs() if p.name[16:].startswith("drink_")][-a.n:]
    finds = handle_finds(dirs)
    if len(finds) < 2:
        print("  need two finds of the handle: one before the pick (rammp-drink pick, or find-handle), one after the "
              "put-down (rammp-drink find-handle), the record on")
        return 1
    b0, b1 = finds[-2], finds[-1]
    dxy, dyaw = walk(b0, b1)
    S = (C.cfg.get("drinking.set_down", None) or {})
    yaw0 = float(S.get("yaw_back_deg", 0.0) or 0.0)
    off0 = np.asarray(S.get("offset_m", None) or [0.0, 0.0], float)
    print("  the handle before (%s) and after (%s): moved %.0f mm (%+.1f, %+.1f), turned %+.1f deg" % (
        b0["run"], b1["run"], 1000 * np.linalg.norm(dxy), *(1000 * dxy), dyaw))
    if np.linalg.norm(dxy) > a.max_m or abs(dyaw) > a.max_deg:
        print("  !! more than %.0f mm or %.0f deg: not a cycle's walk (the cup moved by hand, or another cup?) -- "
              "not proposed" % (1000 * a.max_m, a.max_deg))
        return 1
    return propose({"drinking.set_down.yaw_back_deg": round(yaw0 - dyaw, 1),
                    "drinking.set_down.offset_m": [round(float(v), 4) for v in off0 - dxy]}, "cup-walk", a.yes)


# ------------------------------------------------------------------ carry-caps
def carry_caps(a) -> int:
    RT = C.cfg.motion.free_space.retime
    v, acc = float(RT.carrying_dps), float(RT.carrying_accel_dps2)
    slip = a.slip
    if slip is None and sys.stdin.isatty():
        slip = input("  on the re-timed carrying moves the piece: none / slid / fell ? ").strip().lower()
    factors = {"none": (1.0, 1.0), "slid": (0.85, 0.75), "fell": (0.75, 0.6), "spilled": (0.75, 0.6)}
    if slip not in factors:
        raise SystemExit("--slip none | slid | fell | spilled")
    for p in reversed(all_runs()[-a.n:]):
        r = Run.load(p)
        for e in r.kind("retimed"):
            if e.get("carrying"):
                print("  the latest carrying move: %s, %s s (caps %s) in %s" % (e["label"], e["seconds"], e.get("caps"),
                                                                               p.name))
                break
        else:
            continue
        break
    fv, fa = factors[slip]
    nv, na = max(15.0, round(v * fv, 1)), max(10.0, round(acc * fa, 1))
    print("  rule: slid -> speed x0.85, acceleration x0.75; fell / spilled -> x0.75, x0.6 (floors 15 deg/s, 10 deg/s2)")
    print("  carrying_dps %.1f -> %.1f, carrying_accel_dps2 %.1f -> %.1f" % (v, nv, acc, na))
    if slip == "none":
        print("  nothing to lower")
        return 0
    if not RT.get("use", False):
        print("  (motion.free_space.retime.use is off: these caps take effect only with it on)")
    return propose({"motion.free_space.retime.carrying_dps": nv, "motion.free_space.retime.carrying_accel_dps2": na},
                   "carry-caps", a.yes)


# ------------------------------------------------------------------ replay: the blue finder on a saved frame
def replay_main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rammp kit replay", description="the blue finder again on a run's saved frame")
    ap.add_argument("--run", default=None)
    ap.add_argument("--set", dest="extra", action="append", default=[], metavar="KEY=YAML",
                    help="a blue finder setting for this replay (blue_min=0.1, max_rms_mm=1.5, ...)")
    ap.add_argument("--rim", action="store_true", help="the empty holder's lip (rim_ files) instead of the opening")
    a = ap.parse_args(argv)
    from PIL import Image
    from rammp_feeding import blue_rim
    from rammp_feeding.fork import blue_settings
    from rammp_feeding.kit_eval import pick_run
    d = pick_run("find-fork", a.run)
    if d is None:
        print("no run folder")
        return 2
    pre = "rim_" if a.rim else ""
    cams = sorted(d.rglob(pre + "camera.json"))
    if not cams:
        print("  %s has no %scamera.json / %sdepth_colour.npy: recorded before the kit, or by SAM3" % (d.name, pre, pre))
        return 2
    folder = cams[-1].parent
    cam = json.loads(cams[-1].read_text())
    rgb = np.asarray(Image.open(folder / (pre + "colour.jpg")).convert("RGB"))
    Dc = np.load(folder / (pre + "depth_colour.npy")).astype(float)
    K, Rc = np.asarray(cam["K"], float), np.asarray(cam["Rc"], float)
    kw = blue_settings(**{k.split("=", 1)[0].strip(): yaml.safe_load(k.split("=", 1)[1]) for k in a.extra})
    f = (blue_rim.find_rim if a.rim else blue_rim.find_opening)(rgb, Dc, K, Rc.T @ np.array([0.0, 0.0, 1.0]), **kw)
    rec = folder / ("rim.json" if a.rim else "opening.json")
    was = json.loads(rec.read_text()) if rec.exists() else {}
    print("  %s/%s  settings %s" % (d.name, folder.name, kw))
    if not f.ok:
        print("  REFUSED: %s   (recorded: %s)" % (f.why, "found" if was.get("ok") else was.get("why")))
        return 1
    c = np.asarray(cam["o"], float) + Rc @ f.centre
    print("  FOUND: centre (%.4f %.4f %.4f) base, confidence %.2f, %.2f mm rms, height %.0f mm by %s (depth %s, size %s)"
          % (*c, f.confidence, f.rms_mm, 1000 * f.height_m, f.height_from, f.height_depth_m, f.height_size_m))
    if was.get("centre") is not None and not a.rim:
        print("  recorded opening: %s (%s)" % ([round(v, 4) for v in was["centre"]], was.get("finder")))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rammp kit calc", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="calc", required=True)
    s = sub.add_parser("look-offset")
    s.add_argument("--seen", type=float, nargs=2, metavar=("DX", "DY"))
    s.add_argument("--moved", type=float, nargs=2, metavar=("DX", "DY"))
    s.add_argument("--turn", type=float, default=0.0)
    s.add_argument("--blue-own", action="store_true", help="into utensil.pick.blue.look_offset_m (the blue finder's own)")
    t = sub.add_parser("touch-off")
    t.add_argument("--runs", nargs="*", default=None)
    t.add_argument("--n", type=int, default=3, help="the latest N `state` runs (default 3)")
    t.add_argument("--table", type=float, default=0.180, help="the table's expected z (the sheet: 0.180)")
    t.add_argument("--mark-x", type=float, default=0.600, help="x where the table height is taken (the stand mark)")
    t.add_argument("--beyond", type=float, default=None, help="fingertips beyond the tool frame point (m; default 0)")
    t.add_argument("--urdf", type=Path, default=None)
    t.add_argument("--urdf-tool", type=float, default=0.134, help="the arm model's tool frame (m) where unknown")
    f = sub.add_parser("force-threshold")
    f.add_argument("--key", default="delivery.approach_n")
    f.add_argument("--label", default=None, help="the guarded moves' label contains this")
    f.add_argument("--gauge", type=float, default=None)
    f.add_argument("--margin", type=float, default=0.5, help="kept from both the noise and the contact (0.5: 50%%)")
    f.add_argument("--min-gap", type=float, default=1.0, help="at least this over the noise's peak (N)")
    f.add_argument("--n", type=int, default=10, help="the latest N runs searched")
    c = sub.add_parser("carry-caps")
    c.add_argument("--slip", default=None)
    c.add_argument("--n", type=int, default=10)
    w = sub.add_parser("cup-walk")
    w.add_argument("--runs", nargs="*", default=None, help="the run folders with the two finds (default: the latest)")
    w.add_argument("--n", type=int, default=6, help="the latest N drinking runs searched")
    w.add_argument("--max-m", type=float, default=0.06, help="a walk further than this is refused (m)")
    w.add_argument("--max-deg", type=float, default=30.0, help="a turn more than this is refused (deg)")
    for p in (s, t, f, c, w):
        p.add_argument("--yes", "-y", action="store_true")
    a = ap.parse_args(argv)
    return {"look-offset": look_offset, "touch-off": touch_off, "force-threshold": force_threshold,
            "carry-caps": carry_caps, "cup-walk": cup_walk}[a.calc](a)


if __name__ == "__main__":
    raise SystemExit(main())
