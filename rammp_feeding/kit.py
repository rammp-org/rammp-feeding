"""rammp kit -- the robot session kit (docs/session-kit.md): named presets of settings, applied and reverted in one
command each; evaluators that read a run's record and print PASS or FAIL against numbers; calculators that turn
measurements into settings. Never moves the arm, never talks to ROS.

    rammp kit list                         the presets (config/kit/presets/*.yaml, and the site's own in state_dir/kit/presets)
    rammp kit show NAME                    what a preset sets, and what it changes from now
    rammp kit apply NAME [NAME ...] [--with K=V ...] [--set KEY=YAML ...] [--yes]
                                           into state_dir/kit.yaml (the layer over local.yaml), the diff shown, the
                                           previous state kept for revert
    rammp kit revert [--all]               the last apply (or every one, back to before the first) undone
    rammp kit clear                        the kit layer removed (local.yaml alone again; revertible)
    rammp kit status                       what the layer sets now, which presets are in force, the development code
    rammp kit doctor                       local.yaml and kit.yaml checked: unknown keys (typos), wrong types, poses
    rammp kit eval [TEST] [--run DIR]      a run's record judged (rammp_feeding/kit_eval.py; TEST: auto from the run)
    rammp kit calc NAME                    measurements -> settings (rammp_feeding/kit_calc.py), applied on confirmation
    rammp kit replay [--run DIR] [--set KEY=YAML ...]   the blue finder again on a run's saved frame (no robot)

The layer (state_dir/kit.yaml) sits between local.yaml and the measured wrist mount (rammp_feeding/config.py): the
site's own annotated local.yaml is never rewritten. Under sheppy the node reads it when it starts (sheppy restart
feeding); every rammp command reads it as it starts. The node's own parameters (RAMMP_SET: record, the planner's world
file) stay above it.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from rammp_feeding import config as C

PRESETS = C.CONFIG / "kit" / "presets"
UNSET = object()


# ------------------------------------------------------------------ files
def state() -> Path:
    return Path(C.cfg.deployment.state_dir)


def kit_path() -> Path:
    return state() / C.KIT_FILE


def kit_dir() -> Path:
    d = state() / "kit"
    d.mkdir(parents=True, exist_ok=True)
    return d


def read_yaml(p: Path) -> dict:
    if not p.exists():
        return {}
    d = yaml.safe_load(p.read_text()) or {}
    if not isinstance(d, dict):
        raise ValueError("%s is not a mapping of settings" % p)
    return d


def write_atomic(p: Path, text: str) -> None:
    tmp = p.with_name("." + p.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, p)


def get(d: dict, dotted: str, default=UNSET):
    node = d
    for part in dotted.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return default
    return node


def put(d: dict, dotted: str, value) -> None:
    parts = dotted.split(".")
    for p in parts[:-1]:
        if not isinstance(d.get(p), dict):
            d[p] = {}
        d = d[p]
    d[parts[-1]] = value


def drop(d: dict, dotted: str) -> None:
    parts = dotted.split(".")
    chain = [d]
    for p in parts[:-1]:
        if not isinstance(chain[-1].get(p), dict):
            return
        chain.append(chain[-1][p])
    chain[-1].pop(parts[-1], None)
    for i in range(len(parts) - 2, -1, -1):          # empty mappings left behind: gone too
        if chain[i + 1] == {}:
            chain[i].pop(parts[i], None)


def dump_layer(d: dict) -> str:
    head = ("# The session kit's layer over local.yaml (rammp kit; docs/session-kit.md). Written by rammp kit apply /\n"
            "# revert / clear and calc: edit with those, not by hand. Delete this file (rammp kit clear) and local.yaml\n"
            "# alone is the site's again.\n")
    return head + (yaml.safe_dump(d, sort_keys=True, default_flow_style=None) if d else "{}\n")


# ------------------------------------------------------------------ presets
def preset_dirs() -> list[Path]:
    return [PRESETS, state() / "kit" / "presets"]


def presets() -> dict[str, Path]:
    out = {}
    for d in preset_dirs():
        if d.is_dir():
            for p in sorted(d.glob("*.yaml")):
                out[p.stem] = p                      # (the site's own, later, wins over a shipped one of its name)
    return out


def load_preset(name: str) -> dict:
    ps = presets()
    if name not in ps:
        raise SystemExit("no preset %r -- rammp kit list" % name)
    p = yaml.safe_load(ps[name].read_text()) or {}
    p.setdefault("set", {})
    p.setdefault("unset", [])
    p.setdefault("poses", {})
    p.setdefault("ask", {})
    p["name"] = name
    return p


def defaults() -> dict:
    """config/rammp.yaml with the profiles the site selects: what a key must exist in (a typo is refused)."""
    c = yaml.safe_load((C.CONFIG / "rammp.yaml").read_text())
    for f in filter(None, (v.strip() for v in os.environ.get("RAMMP_DEFAULTS", "").split(","))):
        C._merge(c, yaml.safe_load(Path(os.path.expanduser(f)).read_text()) or {})
    for kind in ("camera", "scene_camera", "utensil", "bowl", "food"):
        folder = "camera" if kind == "scene_camera" else kind
        p = C.CONFIG / folder / (str(C.cfg.profiles[kind]) + ".yaml")
        if p.exists():
            c[kind] = yaml.safe_load(p.read_text())
    return c


# keys this module cannot check against its own defaults (the kit's own criteria), rammp-drinking's settings (in the
# same files; checked only where drinking's defaults are loaded: see drinking_known), and keys a site adds that the
# defaults leave out (dicts the module reads with .get)
FOREIGN = ("kit.",)
OPEN = ("utensil.pick.blue.", "bowl.rim_radius_m", "bowl.height_m", "utensil.opening_m", "utensil.pick.back_look.",
        "arm.tool_from_flange_m", "fakes.")
CHOICES = {"utensil.pick.finder": ("sam3", "blue", "blue_sam3"), "utensil.pick.holder": ("side", "top"),
           "delivery.bite_source": ("joint_torques", "ee_state"), "workspace.user_side": ("+y", "-y", None),
           "utensil.pick.grip_notch_side": ("+y", "-y", "+x", "-x", None),
           "acquisition.break.pivot": ("tip", "piece")}


def drinking_known(base: dict) -> bool:
    """Whether drinking's settings are among the defaults: only when RAMMP_DEFAULTS names its config/drinking.yaml
    (rammp_drinking.config sets that itself). Feeding ships no list of them: drinking vendors feeding, not the other
    way round."""
    return isinstance(base.get("drinking"), dict)


def check_value(key: str, value, base: dict) -> str | None:
    """Why key = value is refused (unknown key, wrong type, not one of its choices), or None."""
    if key.startswith(FOREIGN):
        return None
    if key.startswith("drinking."):
        if not drinking_known(base):
            return None                                # (not validated: doctor says so)
        if key.startswith("drinking.delivery.") and get(base, key) is UNSET and get(base, key[len("drinking."):]) \
                is not UNSET:
            key = key[len("drinking."):]               # (drinking.delivery goes over feeding's delivery: its keys too)
    if key in CHOICES and value not in CHOICES[key]:
        return "%s must be one of %s" % (key, ", ".join(map(str, CHOICES[key])))
    d = get(base, key)
    if d is UNSET:
        parts = key.split(".")
        if key.startswith(OPEN) or any(get(base, ".".join(parts[:i]), UNSET) is None for i in range(1, len(parts))):
            return None                                # (under a mapping the defaults leave null: the site's own)
        parent = key.rsplit(".", 1)[0]
        pv = get(base, parent) if "." in key else base
        near = sorted(k for k in (pv if isinstance(pv, dict) else {}) if k[:4] == key.rsplit(".", 1)[-1][:4])
        return "%s is not a setting%s" % (key, " (did you mean %s?)" % ", ".join(parent + "." + k for k in near)
                                          if near else "")
    if value is None or d is None:
        return None
    if isinstance(d, bool) != isinstance(value, bool):
        return "%s is %s, not %r" % (key, "true / false" if isinstance(d, bool) else type(d).__name__, value)
    if isinstance(d, (int, float)) and not isinstance(d, bool) and not isinstance(value, (int, float)):
        return "%s is a number, not %r" % (key, value)
    if isinstance(d, str) and not isinstance(value, str):
        return "%s is a word, not %r" % (key, value)
    if isinstance(d, list) and not isinstance(value, list):
        return "%s is a list, not %r" % (key, value)
    if isinstance(d, dict) and not isinstance(value, dict):
        return "%s is a mapping, not %r" % (key, value)
    return None


def _substitute(v, answers: dict):
    if isinstance(v, str) and v.startswith("{") and v.endswith("}"):
        name = v[1:-1]
        if name.startswith("cfg:"):
            return C.cfg.get(name[4:], None)
        if name in answers:
            return answers[name]
        raise SystemExit("the preset needs {%s}: --with %s=VALUE" % (name, name))
    if isinstance(v, list):
        return [_substitute(x, answers) for x in v]
    if isinstance(v, dict):
        return {k: _substitute(x, answers) for k, x in v.items()}
    return v


def ask(prompt: str, default: str | None = None) -> str:
    if not sys.stdin.isatty():
        raise SystemExit("needs an answer (%s): run it at a terminal, or give it on the command line" % prompt)
    got = input("  %s%s: " % (prompt, " [%s]" % default if default is not None else "")).strip()
    return got if got else (default or "")


def confirm(what: str, yes: bool = False) -> bool:
    if yes:
        return True
    if not sys.stdin.isatty():
        print("  (not applied: no terminal to confirm at -- add --yes)")
        return False
    return input("  %s [y/N] " % what).strip().lower() in ("y", "yes")


def resolve(names: list[str], withs: list[str], extra: list[str]) -> dict:
    """The presets named (in order) and --set's KEY=YAML, as one change: {set, unset, poses, names, test}."""
    answers = {}
    for w in withs:
        k, sep, v = w.partition("=")
        if not sep:
            raise SystemExit("--with expects NAME=VALUE, got %r" % w)
        answers[k.strip()] = yaml.safe_load(v)
    out = dict(set={}, unset=[], poses={}, names=[], tests=[])
    for n in names:
        p = load_preset(n)
        for a, q in (p.get("ask") or {}).items():
            if a in answers:
                continue
            prompt, default = (q.get("prompt", a), q.get("default", None)) if isinstance(q, dict) else (q, None)
            if not sys.stdin.isatty():         # (scripted: the preset's own default, said; else refused, named)
                if default is None:
                    raise SystemExit("%s needs {%s} (%s) and there is no terminal to ask at: give it with --with "
                                     "%s=VALUE" % (n, a, prompt, a))
                print("  {%s} = %s: %s's default (%s); --with %s=VALUE for another" % (a, default, n, prompt, a))
                answers[a] = default
                continue
            answers[a] = yaml.safe_load(ask(prompt, None if default is None else str(default)))
        for k in p["unset"]:
            out["set"].pop(k, None)
            out["unset"].append(k)
        for k, v in p["set"].items():
            out["set"][k] = _substitute(v, answers)
        out["poses"].update({k: [float(x) for x in v] for k, v in (p["poses"] or {}).items()})
        out["names"].append(n)
        if p.get("test"):
            out["tests"].append(p["test"])
    for e in extra:
        k, sep, v = e.partition("=")
        if not sep:
            raise SystemExit("--set expects KEY=YAML, got %r" % e)
        out["set"][k.strip()] = yaml.safe_load(v)
        out["names"].append("set:" + k.strip())
    return out


def _fmt(v) -> str:
    return "(unset)" if v is UNSET else json.dumps(v, default=str) if not isinstance(v, str) else v


# ------------------------------------------------------------------ the undo stack (state_dir/kit/undo)
def snapshot(label: str, poses: list[str]) -> Path:
    """The files a change touches, kept: kit.yaml and the pose files it writes."""
    d = kit_dir() / "undo" / ("%s_%s" % (datetime.now().strftime("%Y%m%d_%H%M%S_%f"), "".join(c if c.isalnum() or c in "-_" else
                                                                                "_" for c in label)[:60]))
    n = 1
    while d.exists():
        d = d.with_name(d.name + "_%d" % n)
        n += 1
    d.mkdir(parents=True)
    files = {}
    for name in [C.KIT_FILE] + [p + ".json" for p in poses]:
        src = state() / name
        files[name] = src.exists()
        if src.exists():
            shutil.copy2(src, d / name)
    (d / "meta.json").write_text(json.dumps(dict(label=label, t=time.strftime("%F %T"), files=files), indent=1))
    return d


def undo_entries() -> list[Path]:
    u = state() / "kit" / "undo"
    return sorted(p for p in u.iterdir() if p.is_dir()) if u.is_dir() else []


def log_line(text: str) -> None:
    try:
        with open(kit_dir() / "log.txt", "a") as f:
            f.write("%s %s\n" % (time.strftime("%F %T"), text))
    except OSError:
        pass


def frozen() -> C.Cfg:
    """The config now, as a copy (a reload refills C.cfg in place)."""
    return C.Cfg(copy.deepcopy(dict(C.cfg)))


def effective(layer: dict) -> C.Cfg:
    """The config as it would load with this kit layer, the site's other files as they are (loaded from a copy of
    them: the state folder is not touched)."""
    import tempfile
    was = os.environ.get("RAMMP_STATE_DIR")
    with tempfile.TemporaryDirectory(prefix="rammp_kit_") as tmp:
        for name in ("local.yaml", "wrist_mount.json"):
            if (state() / name).exists():
                shutil.copy2(state() / name, Path(tmp) / name)
        (Path(tmp) / C.KIT_FILE).write_text(dump_layer(layer))
        os.environ["RAMMP_STATE_DIR"] = tmp
        try:
            return C.load()
        finally:
            if was is None:
                os.environ.pop("RAMMP_STATE_DIR", None)
            else:
                os.environ["RAMMP_STATE_DIR"] = was


def print_diff(before: C.Cfg, after: C.Cfg, keys: list[str]) -> int:
    n = 0
    shadow = {k for k, _ in C.overrides(os.environ.get("RAMMP_SET", ""))}
    for k in keys:
        a, b = before.get(k, UNSET), after.get(k, UNSET)
        a, b = (json.loads(json.dumps(x, default=str)) if x is not UNSET else x for x in (a, b))
        mark = "  " if a == b else "->"
        print("    %s %-46s %s%s" % (mark, k, _fmt(a) if a == b else "%s  ->  %s" % (_fmt(a), _fmt(b)),
                                     "   (RAMMP_SET overrides it in this process)" if k in shadow else ""))
        n += a != b
    return n


def apply_change(ch: dict, label: str, yes: bool = True, quiet: bool = False) -> bool:
    """Apply {set, unset, poses} to the kit layer and the pose files: checked, the diff shown, the old state kept."""
    base = defaults()
    bad = [w for w in (check_value(k, v, base) for k, v in ch["set"].items()) if w]
    if not drinking_known(base) and any(k.startswith("drinking.") for k in ch["set"]):
        print("  note: drinking.* keys are not validated here (drinking's settings are not loaded): check their spelling")
    for k in ch["poses"]:
        if len(ch["poses"][k]) != 7:
            bad.append("pose %s: 7 joints, not %d" % (k, len(ch["poses"][k])))
    if bad:
        print("  REFUSED, nothing changed:\n" + "\n".join("    " + b for b in bad))
        return False
    layer = read_yaml(kit_path())
    new = json.loads(json.dumps(layer))
    for k in ch["unset"]:
        drop(new, k)
    for k, v in ch["set"].items():
        put(new, k, v)
    before = frozen()
    after = effective(new)
    keys = list(dict.fromkeys(list(ch["set"]) + list(ch["unset"])))
    if not quiet:
        print("  %s -> %s" % (label, kit_path()))
    n = print_diff(before, after, keys)
    for name, q in ch["poses"].items():
        p = state() / (name + ".json")
        was = json.loads(p.read_text()).get("joints_deg") if p.exists() else None
        print("    -> pose %-41s %s  ->  %s" % (name, was if was is None else [round(v, 2) for v in was],
                                                 [round(v, 3) for v in q]))
    if n == 0 and not ch["poses"] and new == layer:
        print("  nothing to change: already in force")
        return True
    if not confirm("apply?", yes):
        return False
    snap = snapshot(label, list(ch["poses"]))
    write_atomic(kit_path(), dump_layer(new))
    for name, q in ch["poses"].items():
        write_atomic(state() / (name + ".json"), json.dumps(dict(joints_deg=[round(v, 3) for v in q],
                                                                 captured=time.strftime("%F %T"),
                                                                 from_kit=label), indent=1))
    C.reload()
    log_line("apply %s: %s%s" % (label, ", ".join("%s=%s" % (k, _fmt(v)) for k, v in ch["set"].items()),
                                 "; poses " + ", ".join(ch["poses"]) if ch["poses"] else ""))
    print("  applied (%s kept: rammp kit revert undoes it)" % snap.name)
    return True


def revert(all_: bool = False) -> int:
    entries = undo_entries()
    if not entries:
        print("  nothing to revert (no rammp kit change kept in %s)" % (state() / "kit" / "undo"))
        return 0
    for e in reversed(entries if all_ else entries[-1:]):
        meta = json.loads((e / "meta.json").read_text())
        before = frozen()
        cur = read_yaml(kit_path())
        prev = read_yaml(e / C.KIT_FILE) if meta["files"].get(C.KIT_FILE) else {}
        keys = sorted(set(C.flat(cur)) | set(C.flat(prev)))
        for name, existed in meta["files"].items():
            dst = state() / name
            if existed:
                shutil.copy2(e / name, dst)
            else:
                dst.unlink(missing_ok=True)
        after = C.reload()
        print("  reverted %s (%s):" % (meta["label"], meta["t"]))
        print_diff(before, after, keys)
        for name in meta["files"]:
            if name.endswith(".json"):
                print("    pose %s %s" % (name[:-5], "restored" if meta["files"][name] else "removed (none before)"))
        done = state() / "kit" / "undone"
        done.mkdir(parents=True, exist_ok=True)
        shutil.move(str(e), str(done / e.name))
        log_line("revert %s" % meta["label"])
    return 0


def clear(yes: bool) -> int:
    layer = read_yaml(kit_path())
    if not layer:
        print("  no kit layer: local.yaml alone already")
        return 0
    return 0 if apply_change(dict(set={}, unset=sorted(C.flat(layer)), poses={}), "clear", yes) else 1


# ------------------------------------------------------------------ status / doctor
def in_force(p: dict) -> bool:
    """Every value the preset sets is what loads now, and every pose it writes is the captured one."""
    try:
        ok = all(json.loads(json.dumps(C.cfg.get(k, None), default=str)) == json.loads(json.dumps(v, default=str))
                 for k, v in p["set"].items() if not (isinstance(v, str) and "{" in v))
        for name, q in (p.get("poses") or {}).items():
            f = state() / (name + ".json")
            have = json.loads(f.read_text()).get("joints_deg") if f.exists() else None
            ok = ok and have is not None and max(abs(float(a) - float(b)) for a, b in zip(have, q)) < 0.01
        return ok and bool(p["set"] or p.get("poses"))
    except Exception:  # noqa: BLE001
        return False


def status() -> int:
    layer = C.flat(read_yaml(kit_path()))
    print("  state %s" % state())
    print("  kit layer %s: %s" % (kit_path(), "%d value(s)" % len(layer) if layer else "none (local.yaml alone)"))
    for k, v in sorted(layer.items()):
        print("    %-48s %s" % (k, _fmt(v)))
    on = [n for n in presets() if in_force(load_preset(n))]
    print("  presets in force: %s" % (", ".join(on) or "none"))
    print("  undo: %d change(s) kept (rammp kit revert)" % len(undo_entries()))
    dev = C.dev_code()
    print("  code: %s" % ("DEVELOPMENT CODE " + dev if dev else "the installed package"))
    for u in C.UNREADABLE:
        print("  UNREADABLE (ignored): %s" % u)
    return 0


def _read_quiet(p: Path) -> dict:
    try:
        return read_yaml(p)
    except (ValueError, yaml.YAMLError):
        return {}


def doctor() -> int:
    """local.yaml and kit.yaml checked against the module's defaults: unknown keys (a typo is silently ignored by the
    loader), wrong types, choices; unreadable files; poses missing; what RAMMP_SET overrides."""
    base, bad, warn = defaults(), [], []
    for name in ("local.yaml", C.KIT_FILE):
        p = state() / name
        try:
            d = read_yaml(p)
        except (ValueError, yaml.YAMLError) as e:
            bad.append("%s unreadable: %s" % (name, str(e).replace("\n", " ")))
            continue
        for k, v in C.flat(d).items():
            why = check_value(k, v, base)
            if why:                                    # (local.yaml: a key no code reads is ignored, so a warning;
                strict = name == C.KIT_FILE or "must be one of" in why   # the kit's own layer is held to the rule)
                (bad if strict else warn).append("%s: %s%s" % (name, why, "" if strict else " -- ignored by the module"))
    if not drinking_known(base):
        mine = [n + ": " + k for n in ("local.yaml", C.KIT_FILE) for k in C.flat(_read_quiet(state() / n))
                if k.startswith("drinking.")]
        if mine:
            warn.append("drinking.* keys NOT validated (%d in this site's files): drinking's settings are not loaded "
                        "here, so a typo in one passes silently. Check them against rammp_drinking's "
                        "config/drinking.yaml, or run doctor with RAMMP_DEFAULTS=<path to that file>" % len(mine))
    from rammp_feeding.cli import poses as pose_names
    for n in pose_names():
        if not (state() / (n + ".json")).exists():
            warn.append("pose %s not captured (rammp capture %s)" % (n, n))
    for k, v in C.overrides(os.environ.get("RAMMP_SET", "")):
        warn.append("RAMMP_SET sets %s=%s over every file in this process" % (k, _fmt(v)))
    for u in C.UNREADABLE:
        bad.append("unreadable, ignored as missing: %s" % u)
    arm_tff = C.cfg.get("arm.tool_from_flange_m", None)          # (the URDF's tool frame is not known without a robot)
    for f in C.NO_TOOL_FRAME:
        warn.append("%s does not record which tool frame it was calibrated in (no tool_from_flange_m); verify with a "
                    "touch-off (rammp kit calc touch-off) or re-run rammp calibrate-wrist, then add the field to silence "
                    "this. Doctor cannot read the URDF's tool frame offline, so it checks only for the field" % f)
    mine = C.cfg.camera.mount.get("tool_from_flange_m", None)
    if arm_tff is not None and mine is not None and max(abs(float(a) - float(b)) for a, b in zip(arm_tff, mine)) > 1e-3:
        warn.append("wrist_mount.json records tool_from_flange_m=%s but arm.tool_from_flange_m is %s: verify with a "
                    "touch-off (rammp kit calc touch-off) or re-run rammp calibrate-wrist" % (_fmt(list(mine)), _fmt(list(arm_tff))))
    for b in bad:
        print("  FAIL %s" % b)
    for w in warn:
        print("  WARN %s" % w)
    print("  %s" % ("OK: every key is a setting" if not bad else "%d problem(s)" % len(bad)))
    return 1 if bad else 0


def list_presets() -> int:
    for n, p in presets().items():
        d = yaml.safe_load(p.read_text()) or {}
        print("  %-22s %s%s" % (n, d.get("title", ""), "  [in force]" if in_force(load_preset(n)) else ""))
    return 0


def show(name: str) -> int:
    p = load_preset(name)
    print("  %s: %s" % (name, p.get("title", "")))
    if p.get("why"):
        print("  " + str(p["why"]).strip().replace("\n", "\n  "))
    for k, v in p["set"].items():
        print("    %-48s %s   (now %s)" % (k, _fmt(v), _fmt(C.cfg.get(k, UNSET))))
    for k in p["unset"]:
        print("    %-48s (unset)   (now %s)" % (k, _fmt(C.cfg.get(k, UNSET))))
    for k, v in p["poses"].items():
        print("    pose %-43s %s" % (k, v))
    for a, q in p["ask"].items():
        print("    asks {%s}: %s" % (a, q.get("prompt", a) if isinstance(q, dict) else q) +
              (" (without a terminal: %s)" % q["default"] if isinstance(q, dict) and "default" in q else ""))
    if p.get("test"):
        print("  then: rammp kit eval %s" % p["test"])
    return 0


# ------------------------------------------------------------------ the command
def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "eval":
        from rammp_feeding.kit_eval import main as eval_main
        return eval_main(argv[1:])
    if argv and argv[0] == "calc":
        from rammp_feeding.kit_calc import main as calc_main
        return calc_main(argv[1:])
    if argv and argv[0] == "replay":
        from rammp_feeding.kit_calc import replay_main
        return replay_main(argv[1:])
    ap = argparse.ArgumentParser(prog="rammp kit", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    s = sub.add_parser("show")
    s.add_argument("name")
    a = sub.add_parser("apply")
    a.add_argument("names", nargs="*")
    a.add_argument("--with", dest="withs", action="append", default=[], metavar="NAME=VALUE")
    a.add_argument("--set", dest="extra", action="append", default=[], metavar="KEY=YAML")
    a.add_argument("--yes", "-y", action="store_true", help="(kept for scripts: apply never asks unless --ask)")
    a.add_argument("--ask", action="store_true", help="confirm before writing")
    r = sub.add_parser("revert")
    r.add_argument("--all", action="store_true")
    c = sub.add_parser("clear")
    c.add_argument("--yes", "-y", action="store_true")
    sub.add_parser("status")
    sub.add_parser("doctor")
    o = ap.parse_args(argv)
    if o.cmd == "list":
        return list_presets()
    if o.cmd == "show":
        return show(o.name)
    if o.cmd == "apply":
        if not o.names and not o.extra:
            ap.error("rammp kit apply NAME [NAME ...] (rammp kit list)")
        ch = resolve(o.names, o.withs, o.extra)
        ok = apply_change(ch, "+".join(ch["names"]), yes=not o.ask)
        if ok and ch["tests"]:
            print("  then run the test, and: rammp kit eval %s" % " / ".join(dict.fromkeys(ch["tests"])))
        return 0 if ok else 1
    if o.cmd == "revert":
        return revert(o.all)
    if o.cmd == "clear":
        return clear(True)
    if o.cmd == "status":
        return status()
    if o.cmd == "doctor":
        return doctor()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
