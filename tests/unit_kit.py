"""The session kit (rammp_feeding/kit.py, kit_eval.py, kit_calc.py; docs/session-kit.md), offline:
  presets   every shipped preset checks against the defaults; apply then revert leaves the state folder as it was
            (local.yaml never rewritten, its comments kept); poses written and restored; typos, wrong types and
            choices refused; clear; all-new-off loads every switch at its default
  layer     no kit.yaml: the config loads exactly as before; kit.yaml sits over local.yaml and under RAMMP_SET
  evals     the Nov 17/19 robot logs (tests/data/kit_runs) and the offline scenarios' own runs, judged as expected
  calcs     look-offset, touch-off (synthetic touches on the packaged arm model), force-threshold, carry-caps
  dev       the development overlay: off unless its folder exists; on, every module from it, and said so
  certify   rammp site set --certify runs (it crashed), on the configured lift
    python3 tests/unit_kit.py"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
WORK = Path(tempfile.mkdtemp(prefix="rammp_kit_test_"))
STATE = WORK / "state"
RUNS = WORK / "runs"
STATE.mkdir()
RUNS.mkdir()
LOCAL = """# a site's own annotated file: the kit must never rewrite it
profiles:
  camera: oak_d_pro          # the wrist camera
utensil:
  glass_to_tip_m: 0.368      # by ruler
  pick:
    use: true
    look_offset_m: [-0.0054, -0.0071, 0.0]   # the old holder
workspace:
  table_extent_m: {x: [0.50, 1.00], y: [-0.60, 0.40]}
  bowl_centre_m: [0.639, -0.223]
  table_height_m: 0.28
record:
  enabled: true
"""
(STATE / "local.yaml").write_text(LOCAL)
for n in ("home", "fork_look", "overlook", "deliver"):
    (STATE / (n + ".json")).write_text(json.dumps(dict(joints_deg=[1, 2, 3, 4, 5, 6, 7])))
os.environ.update(RAMMP_STATE_DIR=str(STATE), RAMMP_SET="deployment.runs_dir=%s" % RUNS)
os.environ.pop("RAMMP_NO_LOCAL", None)

import numpy as np  # noqa: E402

from rammp_feeding import config as C  # noqa: E402
from rammp_feeding import kit, kit_calc, kit_eval  # noqa: E402

DATA = ROOT / "tests" / "data" / "kit_runs"


def quiet(f, *a, **kw):
    buf = io.StringIO()
    with redirect_stdout(buf):
        r = f(*a, **kw)
    return r, buf.getvalue()


def files(d: Path) -> dict:
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file() and "kit/" not in
            str(p.relative_to(d)) + "/" and not str(p.relative_to(d)).startswith("kit/")}


class Presets(unittest.TestCase):
    def setUp(self):
        quiet(kit.revert, True)
        (STATE / C.KIT_FILE).unlink(missing_ok=True)
        C.reload()

    def test_every_shipped_preset_checks(self):
        base = kit.defaults()
        names = kit.presets()
        self.assertGreaterEqual(len(names), 20)
        for n in names:
            p = kit.load_preset(n)
            for k, v in p["set"].items():
                if isinstance(v, str) and "{" in v or isinstance(v, list) and any(isinstance(x, str) for x in v):
                    continue
                self.assertIsNone(kit.check_value(k, v, base), "%s: %s" % (n, k))
            for name, q in p["poses"].items():
                self.assertEqual(len(q), 7, n)

    def test_apply_revert_round_trip_every_preset(self):
        before = files(STATE)
        for n in kit.presets():
            ch = kit.resolve([n], ["E=0.53", "rows=60"], [])
            ok, _ = quiet(kit.apply_change, ch, n)
            self.assertTrue(ok, n)
            self.assertEqual((STATE / "local.yaml").read_text(), LOCAL, "local.yaml rewritten by " + n)
            for k, v in ch["set"].items():
                self.assertEqual(json.dumps(C.cfg.get(k, None)), json.dumps(v), "%s: %s" % (n, k))
            for name, q in ch["poses"].items():
                self.assertEqual(json.loads((STATE / (name + ".json")).read_text())["joints_deg"], q)
            quiet(kit.revert)
            self.assertEqual(files(STATE), before, "revert of %s left the state folder changed" % n)

    def test_stacked_presets_revert_all(self):
        before = files(STATE)
        for n in ("blue-finder", "retime", "guard-approach", "poses-t18"):
            quiet(kit.apply_change, kit.resolve([n], [], []), n)
        self.assertTrue(C.cfg.motion.free_space.retime.use)
        self.assertEqual(C.cfg.utensil.pick.finder, "blue")
        self.assertTrue(kit.in_force(kit.load_preset("poses-t18")))
        quiet(kit.revert)                                  # one step: the poses back, the switches still on
        self.assertFalse(kit.in_force(kit.load_preset("poses-t18")))
        self.assertTrue(C.cfg.delivery.guard_approach)
        quiet(kit.revert, True)
        self.assertEqual(files(STATE), before)
        self.assertFalse(C.cfg.motion.free_space.retime.use)

    def test_all_new_off_is_the_defaults(self):
        quiet(kit.apply_change, kit.resolve(["retime", "soft-hold", "blue-finder", "quick-way-in"], [], []), "on")
        quiet(kit.apply_change, kit.resolve(["all-new-off"], [], []), "all-new-off")
        defaults = kit.defaults()
        for k, v in kit.load_preset("all-new-off")["set"].items():
            if k.startswith("drinking."):
                continue
            d = kit.get(defaults, k, None)
            self.assertEqual(C.cfg.get(k, None), d if d is not kit.UNSET else v, k)
        self.assertTrue(kit.in_force(kit.load_preset("all-new-off")))

    def test_all_new_off_turns_the_stabs_break_off(self):
        """stab, then all-new-off: the break, the straight start, plan_level and arm_links off (opt-in switches); the
        stab's other scoop values stay (the site sets turn_deg and rot_exp: kit revert undoes them)."""
        quiet(kit.apply_change, kit.resolve(["stab"], [], []), "stab")
        self.assertTrue(C.cfg.acquisition["break"]["use"])
        quiet(kit.apply_change, kit.resolve(["all-new-off"], [], []), "all-new-off")
        self.assertFalse(C.cfg.acquisition["break"]["use"])
        self.assertFalse(C.cfg.acquisition.precheck.arm_links)
        self.assertIsNone(C.cfg.acquisition.scoop.turn_after_tip_clears_m)
        self.assertFalse(C.cfg.acquisition.scoop.plan_level)
        self.assertEqual(C.cfg.acquisition.scoop.roll_deg, 0.0)
        self.assertEqual(C.cfg.acquisition.scoop.turn_deg, -90.0)

    BASE = ("site-t18", "force-stand", "record-on", "quick-way-in", "pick-speed")    # (the robot's kit layer, 12-04)

    def site_keys(self) -> dict:
        """Every key the Snorlax base sets: the site and base presets, and config/machines/snorlax.yaml (its local.yaml)."""
        import yaml
        keys = {}
        for n in self.BASE:
            keys.update({k: n for k in kit.load_preset(n)["set"]})
        keys.update({k: "snorlax.yaml" for k in C.flat(yaml.safe_load((ROOT / "config" / "machines" /
                                                                     "snorlax.yaml").read_text()))})
        return keys

    def test_all_new_off_never_writes_a_site_value(self):
        """all-new-off had set utensil.pick.finder sam3 (snorlax.yaml: blue, with site-t18's blue-tuned look offset),
        force.stand.use and quick_way_in false (the robot's base presets: on) and grip_notch_side null (site-t18: -y).
        It writes only the presets' opt-in switches, never a key the site sets: checked for every key, so the next one
        added cannot bring it back."""
        site = self.site_keys()
        clash = {k: site[k] for k in kit.load_preset("all-new-off")["set"] if k in site}
        self.assertEqual(clash, {}, "all-new-off writes site values")
        quiet(kit.apply_change, kit.resolve(list(self.BASE), ["E=0.52"], []), "base")
        before = {k: json.dumps(C.cfg.get(k, None)) for k in site}
        quiet(kit.apply_change, kit.resolve(["all-new-off"], [], []), "all-new-off")
        self.assertEqual({k: json.dumps(C.cfg.get(k, None)) for k in site}, before)

    def test_each_preset_after_all_new_off_has_what_its_test_needs(self):
        """On the Snorlax base, all-new-off then each preset: its own test row can run -- a force test needs a guard
        on and the record (force-moving brings no guard of its own: the base's force.stand.use), a touch test the
        record."""
        quiet(kit.apply_change, kit.resolve(list(self.BASE), ["E=0.52"], []), "base")
        for n in kit.presets():
            p = kit.load_preset(n)
            if n in self.BASE or n == "all-new-off" or not p.get("test"):
                continue
            quiet(kit.apply_change, kit.resolve(["all-new-off", n], ["rows=60"], []), n)
            if p["test"] in ("force", "touch", "drink"):
                self.assertTrue(C.cfg.record.enabled, n)
            if p["test"] == "force":
                self.assertTrue(any(C.cfg.get(k, False) for k in kit_eval.GUARDS), "%s: no guard on" % n)
            quiet(kit.revert)

    def test_a_preset_parameter_without_a_terminal(self):
        """Scripted (no terminal): a parameter the preset gives a default for takes it and says so; one without is
        refused naming --with NAME=VALUE, never a silent exit."""
        from unittest import mock
        with mock.patch.object(sys.stdin, "isatty", return_value=False):
            ch, out = quiet(kit.resolve, ["back-look"], [], [])
            self.assertEqual(ch["set"]["utensil.pick.back_look.occluded_rows"], 60)
            self.assertIn("{rows} = 60", out)
            with self.assertRaises(SystemExit) as e:
                kit.resolve(["site-t18"], [], [])
            self.assertIn("--with E=VALUE", str(e.exception.code))
            self.assertEqual(kit.resolve(["site-t18"], ["E=0.5"], [])["set"]["workspace.table_extent_m.x"], [0.5, 1.0])

    def test_refusals(self):
        before = files(STATE)
        for extra in (["delivery.guard_aproach=true"], ["delivery.guard_approach=yes please"],
                      ["utensil.pick.finder=green"], ["motion.free_space.retime.carrying_dps=fast"]):
            ok, out = quiet(kit.apply_change, kit.resolve([], [], extra), "bad")
            self.assertFalse(ok, extra)
            self.assertIn("REFUSED", out)
        self.assertEqual(files(STATE), before)
        self.assertFalse((STATE / C.KIT_FILE).exists())

    def test_site_t18_fits_the_socket(self):
        """The fork's opening check refuses unless insert_m + floor_clear_m < the socket's depth the engine uses: the
        preset's own opening_m[2] when it sets one (fork.py), else blue_rim.SOCKET_DEPTH."""
        from rammp_feeding import blue_rim
        st = kit.load_preset("site-t18")["set"]
        need = float(st["utensil.pick.insert_m"]) + float(st["utensil.pick.floor_clear_m"])
        opening = st.get("utensil.pick.opening_m")
        depth = float(opening[2]) if opening is not None and len(opening) > 2 else blue_rim.SOCKET_DEPTH
        self.assertLess(need, depth)
        self.assertGreaterEqual(depth - need, 0.002 - 1e-9)

    def test_placeholders_and_clear(self):
        quiet(kit.apply_change, kit.resolve(["site-t18"], ["E=0.52"], []), "site-t18")
        self.assertEqual(C.cfg.workspace.table_extent_m["x"], [0.52, 1.0])
        self.assertEqual(C.cfg.workspace.table_extent_m["y"], [-0.60, 0.40])     # (local.yaml's, kept)
        self.assertEqual(C.cfg.utensil.pick.lift_m, 0.14)
        self.assertEqual(C.cfg.utensil.pick.look_offset_m, [0.0001, -0.0041, 0.0])
        with self.assertRaises(SystemExit):
            kit.resolve(["site-t18"], [], []) if not sys.stdin.isatty() else (_ for _ in ()).throw(SystemExit)
        quiet(kit.clear, True)
        self.assertEqual(C.cfg.workspace.table_height_m, 0.28)
        quiet(kit.revert)                                  # (the clear itself undone)
        self.assertEqual(C.cfg.workspace.table_height_m, 0.145)

    def test_status_and_doctor(self):
        quiet(kit.apply_change, kit.resolve(["blue-finder"], [], []), "blue-finder")
        rc, out = quiet(kit.status)
        self.assertIn("blue-finder", out.split("presets in force:")[1].splitlines()[0])
        (STATE / C.KIT_FILE).write_text("delivery:\n  guard_aproach: true\n")      # a hand edit with a typo
        C.reload()
        rc, out = quiet(kit.doctor)
        self.assertEqual(rc, 1)
        self.assertIn("guard_aproach is not a setting", out)


class Layer(unittest.TestCase):
    def tearDown(self):
        (STATE / C.KIT_FILE).unlink(missing_ok=True)
        os.environ["RAMMP_SET"] = "deployment.runs_dir=%s" % RUNS
        C.reload()

    def test_no_layer_loads_as_before(self):
        (STATE / C.KIT_FILE).unlink(missing_ok=True)
        a = json.dumps(C.load(), sort_keys=True, default=str)
        (STATE / C.KIT_FILE).write_text("{}\n")
        b = json.dumps(C.load(), sort_keys=True, default=str)
        self.assertEqual(a, b)
        self.assertEqual(C.kit_layer(), {})

    def test_order(self):
        (STATE / C.KIT_FILE).write_text("workspace: {table_height_m: 0.18}\nutensil: {pick: {finder: blue}}\n")
        C.reload()
        self.assertEqual(C.cfg.workspace.table_height_m, 0.18)          # over local.yaml
        self.assertEqual(C.cfg.utensil.glass_to_tip_m, 0.368)           # local.yaml's own, kept
        self.assertEqual(C.cfg.utensil.pick.look_offset_m, [-0.0054, -0.0071, 0.0])
        os.environ["RAMMP_SET"] += ",workspace.table_height_m=0.2"
        C.reload()
        self.assertEqual(C.cfg.workspace.table_height_m, 0.2)           # under RAMMP_SET (the node's parameters)
        self.assertTrue(any("kit layer" in line or "session kit" in line for _, line in C.state_report()))

    def test_unreadable_layer_named(self):
        (STATE / C.KIT_FILE).write_text("workspace: [\n")
        C.reload()
        self.assertTrue(any(C.KIT_FILE in u for u in C.UNREADABLE))
        self.assertEqual(C.cfg.workspace.table_height_m, 0.28)


class Evals(unittest.TestCase):
    def ev(self, d, test=None, **kw):
        t, checks, run = kit_eval.evaluate(Path(d), test, **kw)
        return t, {x.name: x for x in checks}, kit_eval.verdict(checks)

    def test_nov_pick_fork(self):
        t, c, ok = self.ev(DATA / "20261119_170438_pick-fork")
        self.assertEqual(t, "pick-fork")
        self.assertAlmostEqual(float(c["find -> grasp"].value.split()[0]), 12.4, places=1)   # (the PR's 10.8-12 s)
        self.assertFalse(c["joint margin"].ok)                         # 6.4 deg at fork_look: under the sheet's 10
        self.assertIn("6.4", c["joint margin"].value)
        self.assertFalse(ok)
        t, c, ok = self.ev(DATA / "20261119_170438_pick-fork", withs=["margin_min_deg=5",
                                                                     "find_fork.rim_z_m=0.373"])
        self.assertTrue(ok, [(x.name, x.value) for x in c.values() if x.ok is False])

    def test_nov_find_fork(self):
        t, c, ok = self.ev(DATA / "20261119_164025_find-fork")
        self.assertEqual(t, "find-fork")
        self.assertTrue(c["opening found"].ok)
        self.assertFalse(c["rim height"].ok)                           # z 0.382: the Nov holder, not t18's 0.296
        t, c, ok = self.ev(DATA / "20261119_164025_find-fork", withs=["find_fork.rim_z_m=0.382",
                                                                     "find_fork.mark_xy_m=[0.50, -0.23]"])
        self.assertTrue(ok)

    def test_nov_feed_stopped(self):
        t, c, ok = self.ev(DATA / "20261117_234411_feed")
        self.assertFalse(ok)
        self.assertIn("25 deg off vertical", c["stopped"].value)
        self.assertFalse(c["joint margin"].ok)                         # 9.8 deg

    def test_nov_state_poses(self):
        t, c, ok = self.ev(DATA / "20261119_172547_state", "poses")
        self.assertTrue(ok)

    def test_offline_scenarios(self):
        """The offline scenarios' own run records: a bite with every force and motion switch on, and the fork's
        round with the blue finder and the look before the put-back."""
        tmp = Path(tempfile.mkdtemp(prefix="kit_scen_"))
        env = dict(os.environ, TMPDIR=str(tmp))
        env.pop("RAMMP_STATE_DIR", None)
        env.pop("RAMMP_SET", None)
        for args, site in ((["tests/test_bite.py", "--force", "--motion"], "level"),
                           (["tests/test_fork.py", "--top", "--blue", "--move", "0.008,-0.006,5"], "tilt30")):
            r = subprocess.run([sys.executable, "-W", "ignore", *args], cwd=ROOT, env=dict(env, RAMMP_TEST_SITE=site),
                               capture_output=True, text=True, timeout=600)
            self.assertIn("GOES THROUGH", r.stdout.strip().splitlines()[-1], r.stdout[-2000:] + r.stderr[-2000:])
        bite = sorted(tmp.glob("rammp_test_*/runs/*_test"))[-1]
        fork = sorted(tmp.glob("rammp_test_*/runs/*_test_fork"))[-1]
        w = ["margin_min_deg=3"]          # (the offline level site's hold reaches 4.9 deg: its geometry, not the kit's)
        # (the fake arm runs a path in a few hundredths of a second, sampled sparsely under load: its tracking is not
        # judged here; test_tracking is the arithmetic)
        t, c, ok = self.ev(bite, "retime", withs=w + ["retime.track_max_deg=90"])
        self.assertTrue(ok, [(x.name, x.value) for x in c.values() if x.ok is False])
        self.assertTrue(any("re-timed from" in str(x.value) for x in c.values()))
        self.assertIn("carrying", c["swing to the user"].value)
        t, c, ok = self.ev(bite, "force", withs=w, expect="clear")
        self.assertTrue(ok, [(x.name, x.value) for x in c.values() if x.ok is False])
        self.assertIn("approach", c)
        t, c, ok = self.ev(bite, "swing", withs=w)
        self.assertTrue(ok)
        self.assertIn("joints", c["swing goal"].value)
        t, c, ok = self.ev(bite, "hold", withs=w)
        self.assertTrue(ok)
        t, c, ok = self.ev(bite, "overlook", withs=w)             # perceive's food_boxes event, from the real code
        self.assertRegex(c["food boxes"].value, r"^0 of \d+ detection\(s\) under 25.0 px .*short side \d+-\d+ px$")
        self.assertTrue(c["food found"].ok)
        t, c, ok = self.ev(fork, "pick-fork", withs=w + ["find_fork.rim_z_m=%s" % self._rim(fork)])
        self.assertTrue(ok, [(x.name, x.value) for x in c.values() if x.ok is False])
        self.assertTrue(c["J6 at the lift's top"].ok)
        t, c, ok = self.ev(fork, "put-fork", withs=w)
        self.assertTrue(c["seated"].ok)
        self.assertTrue(c["empty holder's lip"].ok)
        self.assertTrue(c["lip above the held block"].ok)
        # the replay of the blue finder on the run's own saved frame finds the same opening
        sys.argv = ["x"]
        rc, out = quiet(kit_calc.replay_main, ["--run", str(fork)])
        self.assertEqual(rc, 0, out)
        self.assertIn("FOUND", out)
        shutil.rmtree(tmp, ignore_errors=True)

    def test_tracking(self):
        """A sent path, and the arm following it 0.12 s late with a 0.8 deg wobble on J4 (J7 across +-180)."""
        ct = np.linspace(0, 4, 81)
        cq = np.zeros((81, 7))
        cq[:, 3] = 40 * np.sin(ct)
        cq[:, 6] = 170 + 30 * ct / 4
        tt = np.arange(0, 4.2, 0.02)
        q = np.stack([np.interp(tt - 0.12, ct, cq[:, j]) for j in range(7)], axis=1)
        q[:, 3] += 0.8 * np.sin(9 * tt)
        q[:, 6] = (q[:, 6] + 180) % 360 - 180
        e, lag = kit_eval.tracking(dict(t=tt, q=q, cmd_t=ct, cmd_q=cq), 0.25)
        self.assertAlmostEqual(lag, 0.12, delta=0.02)
        self.assertLess(e, 1.0)
        self.assertGreater(e, 0.6)
        e, lag = kit_eval.tracking(dict(t=tt, q=q, cmd_t=ct, cmd_q=cq), 0.0)     # no shift allowed: the lag shows
        self.assertGreater(e, 3.0)

    @staticmethod
    def _rim(run: Path) -> float:
        return json.loads(sorted(run.rglob("opening.json"))[0].read_text())["centre"][2]


class Calcs(unittest.TestCase):
    def setUp(self):
        quiet(kit.revert, True)
        (STATE / C.KIT_FILE).unlink(missing_ok=True)
        C.reload()

    def args(self, **kw):
        import argparse
        d = dict(yes=True)
        d.update(kw)
        return argparse.Namespace(**d)

    def test_look_offset(self):
        quiet(kit_calc.look_offset, self.args(seen=[2.0, -3.0], moved=None, turn=1.5, blue_own=False))
        self.assertEqual(C.cfg.utensil.pick.look_offset_m, [-0.0074, -0.0041, 0.0])
        self.assertEqual(C.cfg.utensil.pick.look_turn_deg, 1.5)
        quiet(kit.revert)
        quiet(kit.apply_change, kit.resolve(["blue-finder"], [], []), "blue")
        quiet(kit_calc.look_offset, self.args(seen=None, moved=[1.0, 1.0], turn=0.0, blue_own=True))
        self.assertEqual(C.cfg.utensil.pick.blue.look_offset_m, [-0.0044, -0.0061, 0.0])
        self.assertEqual(C.cfg.utensil.pick.look_offset_m, [-0.0054, -0.0071, 0.0])

    def test_touch_off(self):
        """Touches made on the packaged arm model with a 0.120 m tool on a table at z 0.180 tilting 0.5 deg along x,
        recorded by an arm model that believes 0.134: the fit finds the table, the tilt and the 0.120 verdict."""
        from rammp_feeding.kinematics import Chain
        k = Chain((ROOT / "tests" / "arm_flatbot.urdf").read_text())
        true_L, slope, h0 = 0.120, np.tan(np.radians(0.5)), 0.180 - np.tan(np.radians(0.5)) * 0.6
        rng = np.random.default_rng(1)
        seeds = [[0, -40, 180, -100, 0, -60, 90], [0, -20, 180, -90, 0, -70, 90]]
        runs = []
        for i, (x, y, tilt) in enumerate([(0.60, 0.04, 0.0), (0.75, 0.0, 0.0), (0.65, -0.05, 35.0), (0.70, 0.05, 20.0)]):
            th = np.radians(tilt)
            R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]]) @ np.diag([1, -1, -1])
            tip = np.array([x, y, h0 + slope * x])
            flange = tip - R[:, 2] * true_L
            T_believed = flange + R[:, 2] * 0.134
            q = None
            for s in seeds:
                q = k.ik(T_believed, R, s) if hasattr(k, "ik") else None
                if q is not None:
                    break
            what = "state" if i < 2 else "touch-table"              # (rammp touch-table: the onset, then backed off)
            d = RUNS / ("20261210_09%02d00_%s" % (i, what))
            d.mkdir(parents=True, exist_ok=True)
            T_noisy = T_believed + rng.normal(0, 0.0005, 3)
            (d / "session.json").write_text(json.dumps(dict(what=what)))
            at = dict(kind="at", name="now" if i < 2 else "touch", joints=list(q or [0] * 7), tool=T_noisy.tolist(),
                      rot=R.tolist(), tool_from_flange=[0, 0, 0.134])
            after = [] if i < 2 else [dict(at, name="now", tool=(T_noisy + [0, 0, 0.005]).tolist())]
            (d / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in [at] + after))
            runs.append(d.name)
        rc, out = quiet(kit_calc.touch_off, self.args(runs=runs, n=4, table=0.180, mark_x=0.6, beyond=0.0, urdf=None,
                                                      urdf_tool=0.134))
        self.assertIn("0.120 (no puck)", out.split("fit:")[1].splitlines()[0])
        self.assertNotIn("NOT SURE", out)
        self.assertAlmostEqual(C.cfg.workspace.table_height_m, 0.180, delta=0.002)
        self.assertEqual(C.cfg.arm.tool_from_flange_m, [0.0, 0.0, 0.12])
        self.assertIn("tilting 0.5", out)
        rc, out = quiet(kit_calc.touch_off, self.args(runs=runs[:2], n=2, table=0.180, mark_x=0.6, beyond=0.0,
                                                      urdf=None, urdf_tool=0.134))
        self.assertIn("cannot be told", out)                          # no tilted touch: no verdict
        for r in runs:
            shutil.rmtree(RUNS / r)

    def test_force_threshold(self):
        d = RUNS / "20261210_100000_deliver"
        d.mkdir(parents=True)
        (d / "session.json").write_text(json.dumps(dict(what="deliver")))
        (d / "events.jsonl").write_text("")
        t = np.linspace(0, 3, 150)
        noise = np.c_[t, 0.6 * np.sin(7 * t), 0.4 * np.cos(5 * t), 1.2 * np.sin(3 * t)]   # peak ~1.3 N
        np.savez(d / "100001.000_force_approach.npz", trace=noise, base=np.zeros(6), limits=[4.0, np.nan, np.nan],
                 axis=np.zeros(3))
        rc, out = quiet(kit_calc.force_threshold, self.args(key="delivery.approach_n", label=None, gauge=6.0,
                                                            margin=0.5, min_gap=1.0, n=5))
        peak = float(np.linalg.norm(noise[:, 1:], axis=1).max())
        self.assertAlmostEqual(C.cfg.delivery.approach_n, round(max(peak * 1.5, peak + 1.0), 2), places=2)
        quiet(kit.revert)
        rc, out = quiet(kit_calc.force_threshold, self.args(key="delivery.approach_n", label=None, gauge=2.0,
                                                            margin=0.5, min_gap=1.0, n=5))
        self.assertIn("no threshold keeps", out)
        self.assertAlmostEqual(C.cfg.delivery.approach_n, round((peak + 2.0) / 2, 2), places=2)
        shutil.rmtree(d)

    def test_carry_caps(self):
        quiet(kit_calc.carry_caps, self.args(slip="slid", n=5))
        self.assertEqual(C.cfg.motion.free_space.retime.carrying_dps, 38.2)
        self.assertEqual(C.cfg.motion.free_space.retime.carrying_accel_dps2, 22.5)
        quiet(kit_calc.carry_caps, self.args(slip="fell", n=5))
        self.assertEqual(C.cfg.motion.free_space.retime.carrying_dps, max(15.0, round(38.2 * 0.75, 1)))
        self.assertEqual(C.cfg.motion.free_space.retime.carrying_accel_dps2, 13.5)

    def test_not_applied_without_confirmation(self):
        before = files(STATE)
        quiet(kit_calc.carry_caps, self.args(slip="slid", n=5, yes=False))    # (no terminal: never applied)
        self.assertEqual(files(STATE), before)


class Dev(unittest.TestCase):
    def run_py(self, code: str, **env) -> str:
        e = dict(os.environ, **env)
        r = subprocess.run([sys.executable, "-c", code], cwd=str(WORK), env=e, capture_output=True, text=True,
                           timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout + r.stderr

    def test_overlay(self):
        dev = WORK / "devroot"
        shutil.copytree(ROOT / "rammp_feeding", dev / "rammp_feeding", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(ROOT / "config", dev / "config")          # (as rammp-dev and kit-push lay it out)
        g = dev / "rammp_feeding" / "geometry.py"
        g.write_text(g.read_text() + "\nDEV_MARKER = 'from the overlay'\n")
        (dev / "DEV_INFO.json").write_text(json.dumps(dict(commit="abc123 +local edits")))
        code = ("import sys; sys.path.insert(0, %r)\nimport rammp_feeding\nfrom rammp_feeding import geometry, config\n"
                "print(getattr(geometry, 'DEV_MARKER', 'installed'), '|', config.dev_code(), '|', geometry.__file__)"
                % str(ROOT))
        out = self.run_py(code, RAMMP_DEV_DIR=str(dev))
        self.assertIn("from the overlay", out)
        self.assertIn("DEVELOPMENT CODE", out)                         # (stderr, at import)
        self.assertIn("abc123", out)
        self.assertIn(str(dev / "rammp_feeding" / "geometry.py"), out)
        shutil.rmtree(dev / "config")                              # (code alone: the installed package's configs)
        self.assertIn("from the overlay", self.run_py(code, RAMMP_DEV_DIR=str(dev)))
        out = self.run_py(code, RAMMP_DEV_DIR=str(WORK / "nothing_here"))
        self.assertIn("installed |  |", out)
        self.assertNotIn("DEVELOPMENT", out)
        out = self.run_py(code, RAMMP_DEV_DIR=str(dev), RAMMP_NO_DEV="1")
        self.assertNotIn("from the overlay", out)


class Certify(unittest.TestCase):
    def test_site_set_certify_runs_on_the_configured_lift(self):
        from rammp_feeding import certify, site
        got = {}

        def fake(urdf, spec, curobo_dir=None, sweep=False):
            got.update(urdf=Path(urdf), spec=spec)
            return dict(site="x", urdf=str(urdf), base_frame="arm_mount", tool_from_flange_m=[0, 0, 0.134],
                        robot_collision_links=0, curobo_layers=0, all_ok=True,
                        **{k: dict(ok=True, joints_deg=[0] * 7) for k in ("home", "overlook", "deliver", "fork_look")})
        real = certify.certify_site
        certify.certify_site = fake
        try:
            quiet(kit.apply_change, kit.resolve(["site-t18"], ["E=0.53"], []), "site-t18")
            rc, out = quiet(site.main, ["set", "--certify", "--fork-at", "0.60", "0.04", "0.296"])
        finally:
            certify.certify_site = real
            quiet(kit.revert, True)
        self.assertEqual(rc, 0, out)
        self.assertTrue(got["urdf"].exists())
        self.assertEqual(got["spec"].holder_lift_m, 0.14)              # the site's lift, not the dataclass's 0.07
        self.assertEqual(got["spec"].table_z, 0.145)
        self.assertEqual(got["spec"].holder_at, (0.60, 0.04, 0.296))

    def test_standalone_certify_follows_lift(self):
        from rammp_feeding import certify
        got = {}
        real = certify.certify_site
        certify.certify_site = lambda urdf, spec, curobo_dir=None, sweep=False: (got.update(spec=spec, urdf=urdf), dict(
            site="x", urdf=str(urdf), base_frame="b", tool_from_flange_m=[0, 0, 0.134], robot_collision_links=0,
            curobo_layers=0, all_ok=True, **{k: dict(ok=True, joints_deg=[0] * 7) for k in
                                             ("home", "overlook", "deliver", "fork_look")}))[1]
        try:
            quiet(certify.main, [])
            self.assertEqual(got["spec"].holder_lift_m, float(C.cfg.utensil.pick.lift_m))
            quiet(certify.main, ["--lift", "0.12"])
            self.assertEqual(got["spec"].holder_lift_m, 0.12)
        finally:
            certify.certify_site = real


def mkrun(name: str, events: list, opening=None, force=None, log="", cfg=None) -> Path:
    """A run folder written by hand: the events of a command (kind, plus fields), and what it saved."""
    d = Path(tempfile.mkdtemp(prefix="kit_run_", dir=WORK)) / ("20261203_120000_" + name)
    d.mkdir(parents=True)
    (d / "session.json").write_text(json.dumps(dict(what=name)))
    (d / "events.jsonl").write_text("\n".join(json.dumps(dict(t=1.0, **e)) for e in events) + "\n")
    (d / "log.txt").write_text(log)
    if cfg:
        import yaml
        (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    if opening is not None:
        (d / "find_fork").mkdir()
        (d / "find_fork" / "opening.json").write_text(json.dumps(opening))
    if force is not None:
        np.savez(d / "100001.000_force_approach.npz", **force)
    return d


class Expected(unittest.TestCase):
    """Tests whose right result is a refusal or a stop: --expect says so; without it, behaviour is as before."""
    FOUND = dict(finder="blue", centre=[0.6, 0.04, 0.296], size_m=[0.02, 0.01], depth_m=0.03)

    def ev(self, d, test, **kw):
        t, checks, run = kit_eval.evaluate(Path(d), test, **kw)
        return {x.name: x for x in checks}, kit_eval.verdict(checks)

    def test_finder_refusal_is_the_pass(self):
        gone = mkrun("find-fork", [dict(kind="stopped", command="find-fork", reason="the blue finder found no opening"),
                                   dict(kind="done", command="find-fork", rc=1)],
                     opening=dict(finder="blue", centre=None, why="no blue block in view"))
        c, ok = self.ev(gone, "find-fork")
        self.assertFalse(ok)                                           # (without --expect: as before)
        c, ok = self.ev(gone, "find-fork", expect="refuse")
        self.assertTrue(ok, [(x.name, x.value) for x in c.values()])
        self.assertIn("no blue block in view", c["finder refused"].value)

    def test_opening_turned_is_the_pass(self):
        turned = mkrun("find-fork", [dict(kind="stopped", command="find-fork", reason="the opening's long side is 40 "
                                          "deg round from fork_look's fingers (at most 15)"),
                                     dict(kind="done", command="find-fork", rc=1)], opening=self.FOUND)
        c, ok = self.ev(turned, "find-fork", expect="refuse")
        self.assertTrue(ok, [(x.name, x.value) for x in c.values()])
        self.assertIn("40 deg", c["refused"].value)
        self.assertFalse(self.ev(turned, "find-fork")[1])

    def test_no_refusal_fails_expect_refuse(self):
        fine = mkrun("find-fork", [dict(kind="done", command="find-fork", rc=0)], opening=self.FOUND)
        c, ok = self.ev(fine, "find-fork", expect="refuse")
        self.assertFalse(ok)
        self.assertFalse(c["refused"].ok)
        self.assertTrue(self.ev(fine, "find-fork")[1])                 # (and without it, a found opening passes)

    def test_rim_height_hint_names_the_way_to_pass_a_shimmed_holder(self):
        """The rim judged against the run's table + the lip's CAD height (0.18 + 0.116 = 0.296 here)."""
        shimmed = mkrun("find-fork", [dict(kind="done", command="find-fork", rc=0)],
                        opening=dict(self.FOUND, centre=[0.6, 0.04, 0.316]), cfg={"workspace": {"table_height_m": 0.18}})
        c, ok = self.ev(shimmed, "find-fork")
        self.assertFalse(c["rim height"].ok)
        self.assertIn("--with find_fork.rim_above_table_m=0.136", c["rim height"].criterion)
        c, ok = self.ev(shimmed, "find-fork", withs=["find_fork.rim_above_table_m=0.136"])
        self.assertTrue(ok)
        c, ok = self.ev(shimmed, "find-fork", withs=["find_fork.rim_z_m=0.316"])     # (a fixed height, as before)
        self.assertTrue(ok)

    def test_rim_height_from_the_robots_table(self):
        """Snorlax 12-03: the table 0.145 by touch, the finder's rim 0.2636: within 10 mm of 0.145 + 0.116; with no
        table in the run's config, not judged."""
        run = mkrun("find-fork", [dict(kind="done", command="find-fork", rc=0)],
                    opening=dict(self.FOUND, centre=[0.6, 0.04, 0.2636]), cfg={"workspace": {"table_height_m": 0.145}})
        c, ok = self.ev(run, "find-fork")
        self.assertTrue(c["rim height"].ok, c["rim height"])
        run = mkrun("find-fork", [dict(kind="done", command="find-fork", rc=0)],
                    opening=dict(self.FOUND, centre=[0.6, 0.04, 0.2636]))
        c, ok = self.ev(run, "find-fork")
        self.assertIsNone(c["rim height"].ok)

    def guard_run(self, stopped=True):
        tr = np.array([[0.0, 0, 0, 0.1], [0.5, 0, 0, 4.5]] if stopped else [[0.0, 0, 0, 0.1], [0.5, 0, 0, 0.2]])
        ev = [dict(kind="move", label="approach", planned_s=2.0, seconds=0.6,
                   outcome="4.5 N on the tool (at most 4.0) -- it met something" if stopped else "done")]
        if stopped:
            ev += [dict(kind="force_stop", label="approach", felt=dict(kind="contact")),
                   dict(kind="present_refused", why="the approach stopped"),
                   dict(kind="move", label="retract", planned_s=1.0, seconds=1.0, outcome="done"),
                   dict(kind="done", command="deliver", rc=8)]
        else:
            ev += [dict(kind="done", command="deliver", rc=0)]
        return mkrun("deliver", ev, force=dict(trace=tr, base=np.zeros(6), limits=np.array([4.0, np.nan, np.nan]),
                                               axis=np.zeros(3)))

    def test_guard_stop_on_contact_is_the_pass(self):
        d = self.guard_run()
        c, ok = self.ev(d, "force", expect="trip")
        self.assertTrue(ok, [(x.name, x.value) for x in c.values() if x.ok is False])
        self.assertTrue(c["command"].ok)
        self.assertTrue(c["presentation refused"].ok)
        self.assertTrue(c["move approach"].ok)
        self.assertFalse(self.ev(d, "force")[1])                       # (without --expect: the stop is a FAIL)

    def test_no_contact_expected_still_requires_no_stop(self):
        d = self.guard_run()
        c, ok = self.ev(d, "force", expect="clear")
        self.assertFalse(ok)
        self.assertFalse(c["presentation refused"].ok)
        self.assertFalse(c["command"].ok)
        c, ok = self.ev(self.guard_run(stopped=False), "force", expect="clear")
        self.assertTrue(ok, [(x.name, x.value) for x in c.values() if x.ok is False])

    def seat_run(self, peak, meant=True):
        """The put-back's way onto the seat stopped by its guard (force.stand, a 1.5 N limit back along) where the
        holder took the block: fork.py's _into calls that the move's end (stop_meant) -- the twin's 2.9 N."""
        ev = [dict(kind="move", label="into the stand", planned_s=4.0, seconds=3.9,
                   outcome="%.1f N back against the way it goes (at most 1.5)" % peak),
              dict(kind="force_stop", label="into the stand", felt=dict(kind="along", along_n=peak))]
        if meant:
            ev.append(dict(kind="stop_meant", label="into the stand", done="seated", short_m=0.0004, along_n=peak))
        ev.append(dict(kind="done", command="put-fork", rc=0))
        d = mkrun("put-fork", ev)
        np.savez(d / "100001.000_force_into_the_stand.npz", trace=np.array([[0.0, 0, 0, 0.1], [3.9, 0, 0, peak]]),
                 base=np.zeros(6), limits=np.array([np.nan, 1.5, 3.0]), axis=np.array([0.0, 0, -1]))
        return d

    def test_no_force_trace_names_the_switch(self):
        """force-moving after the old all-new-off: no guard on, so no trace -- kit eval says which switch is off."""
        cfg = {"record": {"enabled": True}, "force": {"moving": {"use": True}, "stand": {"use": False}}}
        c, ok = self.ev(mkrun("pick-fork", [dict(kind="done", command="pick-fork", rc=0)], cfg=cfg), "force")
        self.assertIn("every force guard is off", c["guarded moves"].value)
        self.assertIn("force.moving.use is on", c["guarded moves"].value)

    def test_the_seat_reached_by_contact_is_not_a_failed_move(self):
        """Snorlax 12-04 (runs 065228): the one guarded seat stop read 5.4 N against a 3 N limit; the twin 2.9 N against
        1.5. The stop is the move's end: the move row passes and the stop is judged by its peak
        (force.end_contact_max_n 6.0), with or without --expect clear."""
        for expect in (None, "clear"):
            c, ok = self.ev(self.seat_run(2.9), "force", expect=expect)
            self.assertTrue(ok, [(x.name, x.value) for x in c.values() if x.ok is False])
            self.assertTrue(c["move into the stand"].ok)
            self.assertTrue(c["into_the_stand"].ok)
        c, ok = self.ev(self.seat_run(7.0), "force", expect="clear")       # (harder than the robot ever saw: a FAIL)
        self.assertFalse(c["into_the_stand"].ok)
        c, ok = self.ev(self.seat_run(2.9, meant=False), "force")           # (a stop the engine did not call its end)
        self.assertFalse(c["move into the stand"].ok)

    FLOOR = dict(kind="touch", label="onto the opening's floor", met="along", tip_at=[0.42, 0.02, 0.17],
                 tool_at=[0.42, 0.02, 0.21], stop_tool=[0.42, 0.02, 0.21], travelled_m=0.0302, overtravel_m=0.000003,
                 latency_s=0.0372, force_n=[0, 0, 1.2], expect="contact", min_travel_m=0.0)

    def test_the_datums_fast_leg_meeting_nothing_is_the_pass(self):
        """The twin on 6df2ef4: force.stand.datum's fast leg "into the opening" (min_travel past its end: meant to meet
        nothing) recorded met None, and kit eval touch FAILED every datum pick and put-back on it."""
        fast = dict(kind="touch", label="into the opening", met=None, travelled_m=0.0753, expect="nothing")
        c, ok = self.ev(mkrun("pick-fork", [fast, self.FLOOR, dict(kind="done", command="pick-fork", rc=0)]), "touch")
        self.assertTrue(ok, [(x.name, x.value) for x in c.values() if x.ok is False])
        self.assertTrue(c["touch into the opening"].ok)
        self.assertIn("pass-through", c["touch into the opening"].value)
        hit = dict(fast, met="along", tip_at=[0.42, 0.02, 0.2], tool_at=[0.42, 0.02, 0.24], stop_tool=[0.42, 0.02, 0.24],
                   travelled_m=0.031, overtravel_m=0.0004, latency_s=0.05, force_n=[0, 0, 1.4], min_travel_m=1.0753)
        c, ok = self.ev(mkrun("pick-fork", [hit, dict(kind="stopped", reason="into the opening STOPPED: met something"),
                                            dict(kind="done", command="pick-fork", rc=1)]), "touch")
        self.assertFalse(c["touch into the opening"].ok)                 # (a contact on the fast leg: the fault)
        self.assertIn("EARLY", c["touch into the opening"].value)
        self.assertFalse(ok)

    def test_a_touch_meant_to_meet_that_met_nothing_still_fails(self):
        for e in (dict(kind="touch", label="onto the table", met=None, travelled_m=0.06, expect="contact"),
                  dict(kind="touch", label="onto the table", met=None, travelled_m=0.06)):   # (records from before)
            c, ok = self.ev(mkrun("touch-table", [e, dict(kind="done", command="touch-table", rc=0)]), "touch")
            self.assertFalse(c["touch onto the table"].ok)
        early = dict(self.FLOOR, travelled_m=0.005, min_travel_m=0.020)
        c, ok = self.ev(mkrun("pick-fork", [early, dict(kind="done", command="pick-fork", rc=1)]), "touch")
        self.assertFalse(c["touch onto the opening's floor"].ok)

    def test_rc8_without_a_guard_stop_is_not_excused(self):
        d = mkrun("deliver", [dict(kind="present_refused", why="no face"), dict(kind="done", command="deliver", rc=8)],
                  force=dict(trace=np.array([[0.0, 0, 0, 0.1], [0.5, 0, 0, 0.2]]), base=np.zeros(6),
                             limits=np.array([4.0, np.nan, np.nan]), axis=np.zeros(3)))
        c, ok = self.ev(d, "force", expect="trip")
        self.assertFalse(ok)
        self.assertFalse(c["command"].ok)
        self.assertFalse(c["presentation refused"].ok)


class ForceNoise(unittest.TestCase):
    def run_of(self, sd, seconds=12.0, base=(0.0, 0.0, 0.0, 0, 0, 0)):
        t = np.arange(0.0, seconds, 0.02)
        F = np.random.default_rng(1).normal(0.0, sd, (len(t), 3))
        return mkrun("test", [dict(kind="done", command="test", rc=0)], force=dict(
            trace=np.column_stack([t, F]), base=np.array(base, float), limits=np.array([np.nan] * 3), axis=np.zeros(3)))

    def ev(self, d, **kw):
        t, checks, run = kit_eval.evaluate(d, "force", **kw)
        return {x.name: x for x in checks}

    def test_the_default_is_a_standard_deviation_of_0_3_n(self):
        self.assertEqual(kit_eval.criteria([], kit_eval.Run.load(self.run_of(0.1)))["force"]["rest_std_n"], 0.3)

    def test_std_judged_at_rest(self):
        c = self.ev(self.run_of(0.1), rest=True)
        self.assertTrue(c["rest noise (std) approach"].ok, c["rest noise (std) approach"].value)
        self.assertIn("std 0.1", c["rest noise (std) approach"].value)
        c = self.ev(self.run_of(0.5), rest=True)
        self.assertFalse(c["rest noise (std) approach"].ok)             # (0.5 N of noise: far past 0.3, well under 3)

    def test_std_not_judged_without_rest_or_when_short(self):
        c = self.ev(self.run_of(0.5))
        self.assertIsNone(c["rest noise (std) approach"].ok)
        self.assertIn("not judged", c["rest noise (std) approach"].value)
        c = self.ev(self.run_of(0.1, seconds=4.0), rest=True)
        self.assertIsNone(c["rest noise (std) approach"].ok)
        self.assertIn("4.0 s recorded", c["rest noise (std) approach"].value)

    def test_the_3_n_is_the_zero_offset_not_noise(self):
        """Printed, not judged: Snorlax 12-04's stand moves started at 0.9-5.7 N with nothing touching (the estimate's
        standing bias), the twin's 3.6 N with the block held; past force.bias_max_n it is flagged in the text."""
        c = self.ev(self.run_of(0.1, base=(2.0, 2.0, 0, 0, 0, 0)))      # 2.8 N: under the 3 N
        self.assertIsNone(c["zero offset approach"].ok)
        self.assertIn("offset, not noise", c["zero offset approach"].value)
        self.assertNotIn("over 3.0 N", c["zero offset approach"].value)
        c = self.ev(self.run_of(0.1, base=(5.53, 1.26, 0, 0, 0, 0)))    # (the robot's 065228 put-back: 5.67 N)
        self.assertIsNone(c["zero offset approach"].ok)
        self.assertIn("over 3.0 N", c["zero offset approach"].value)
        self.assertNotIn("zero approach", c)                            # (the old, misleading name)


class DrinkRuns(unittest.TestCase):
    def test_run_folder_names_are_drinkings(self):
        for what in ("drink_pick", "drink_sip", "drink_put_down", "drink_drink", "drink_putdown_drink"):
            self.assertEqual(kit_eval.AUTO[what], "drink", what)
            self.assertIn(what, kit_eval.WHAT["drink"])
        for old in ("pick-up-drink", "give-sip", "put-down-drink"):
            self.assertNotIn(old, kit_eval.WHAT["drink"])
        root = Path(tempfile.mkdtemp(prefix="kit_runs_", dir=WORK))
        for n in ("20261203_100000_drink_pick", "20261203_110000_pick-fork", "20261203_120000_drink_put_down",
                  "20261203_130000_state"):
            (root / n).mkdir()
        os.environ["RAMMP_SET"] = "deployment.runs_dir=%s" % root
        C.reload()
        try:
            self.assertEqual(kit_eval.pick_run("drink", None).name, "20261203_120000_drink_put_down")
            self.assertEqual(kit_eval.pick_run("force", None).name, "20261203_120000_drink_put_down")
        finally:
            os.environ["RAMMP_SET"] = "deployment.runs_dir=%s" % RUNS
            C.reload()

    def put_down(self, log="", outcome="done", stopped="", set_down=True):
        ev = [dict(kind="move", label="set the cup down", planned_s=1.0, seconds=1.0, outcome=outcome)]
        if stopped:
            ev.append(dict(kind="stopped", command="put-down", reason=stopped))
        d = mkrun("drink_put_down", ev + [dict(kind="done", command="put-down", rc=1 if stopped else 0)], log=log,
                  cfg=dict(drinking=dict(set_down=dict(use=set_down))))
        t, checks, run = kit_eval.evaluate(d, "drink")
        return {x.name: x for x in checks}["cup landing"]

    def test_cup_landing(self):
        c = self.put_down(log="12:00:00.100     the cup landed 9 mm above where it stood (2.6 N up)\n")
        self.assertTrue(c.ok)
        self.assertIn("9 mm", c.value)
        c = self.put_down(stopped="set the cup down STOPPED: 2.6 N back up the way down, 22 mm above where it stood "
                                  "-- something under or beside the cup?", outcome="stopped")
        self.assertFalse(c.ok)
        self.assertIn("22 mm", c.value)
        self.assertTrue(self.put_down().ok)                              # (the guard felt no table above it)

    def test_cup_landing_not_judged_says_why(self):
        c = self.put_down(set_down=False)
        self.assertIsNone(c.ok)
        self.assertTrue(c.value.startswith("not judged: drinking.set_down.use and .touch are off"), c.value)
        d = mkrun("drink_pick", [dict(kind="done", command="pick", rc=0)])
        t, checks, run = kit_eval.evaluate(d, "drink")
        c = {x.name: x for x in checks}["cup landing"]
        self.assertIsNone(c.ok)
        self.assertTrue(c.value.startswith("not judged: no 'set the cup down'"), c.value)


class CupLetGo(unittest.TestCase):
    def test_the_release_check_judged(self):
        for ok, want in ((True, True), (False, False)):
            d = mkrun("drink_put_down", [dict(kind="release_check", diff_n=0.3 if ok else 6.8, max_n=1.0, ok=ok),
                                         dict(kind="done", command="put-down", rc=0)])
            t, checks, run = kit_eval.evaluate(d, "drink")
            self.assertIs({x.name: x for x in checks}["cup let go"].ok, want)
        d = mkrun("drink_put_down", [dict(kind="put_down"), dict(kind="done", command="put-down", rc=0)])
        t, checks, run = kit_eval.evaluate(d, "drink")
        self.assertIsNone({x.name: x for x in checks}["cup let go"].ok)


class DrinkHandle(unittest.TestCase):
    """drink's handle rows, from handle.json and the opening's log line (drinking's handle.find)."""
    UP = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]       # x up, the face's normal level (columns: x, y, n)
    OPENING = "12:00:00.100   the handle's opening 104 x 62 mm (high x across), 9 mm from its outline's centre\n"
    SITE = dict(workspace=dict(table_height_m=0.18),
                drinking=dict(mug=dict(handle_centre_above_bottom_m=0.150), table=dict(height_m=None)))

    def find(self, points=4000, z=0.343, R=None, opening=True, cfg=None, found=True, withs=()):
        d = mkrun("drink_find_handle", [dict(kind="done", command="find-handle", rc=0)],
                  log=self.OPENING if opening else "",
                  cfg=cfg or self.SITE)
        (d / "find").mkdir()
        h = dict(p=[0.62, 0.20, z], R=R or self.UP, points=points, score=0.8, size_m=[0.2, 0.05]) if found else None
        why = None if found else "the handle's mask has 16 depth points (at least 80)"
        (d / "find" / "handle.json").write_text(json.dumps(dict(handle=h, why=why, detections=[])))
        t, checks, run = kit_eval.evaluate(d, "drink", withs=withs)
        return {x.name: x for x in checks}, kit_eval.verdict(checks)

    def test_a_good_find_passes(self):
        c, ok = self.find()
        self.assertTrue(ok, [(x.name, x.value) for x in c.values()])
        self.assertIn("4000 kept", c["handle points"].value)
        self.assertIn("0.0 deg off vertical", c["handle face tilt"].value)
        self.assertTrue(c["handle height"].value.startswith("+13 mm"), c["handle height"].value)   # (the bias: shown)
        self.assertIn("104 x 62 mm", c["handle opening"].value)

    def test_each_row_fails(self):
        self.assertFalse(self.find(points=124)[0]["handle points"].ok)              # (over the engine's 80: still FAIL)
        n = np.radians(20.0)                                                        # the face tipped back 20 deg
        R = np.array([[np.cos(n), 0, np.sin(n)], [0, 1, 0], [-np.sin(n), 0, np.cos(n)]]) @ np.array(self.UP)
        c = self.find(R=R.tolist())[0]["handle face tilt"]
        self.assertFalse(c.ok)
        self.assertIn("20.0 deg", c.value)
        c = self.find(z=0.300)[0]["handle height"]
        self.assertFalse(c.ok)
        self.assertTrue(c.value.startswith("-30 mm"), c.value)
        self.assertFalse(self.find(z=0.352)[0]["handle height"].ok)                # +22 mm
        self.assertFalse(self.find(opening=False)[0]["handle opening"].ok)
        self.assertIsNone(self.find(opening=False, withs=["drink.handle_opening=false"])[0]["handle opening"].ok)

    def test_not_found_and_not_judged(self):
        c, ok = self.find(found=False)
        self.assertFalse(ok)
        self.assertFalse(c["handle found"].ok)
        self.assertNotIn("handle points", c)
        c = self.find(cfg=dict(workspace=dict(table_height_m=0.18)))[0]["handle height"]
        self.assertIsNone(c.ok)
        self.assertIn("handle_centre_above_bottom_m not set", c.value)
        c = self.find(cfg=dict(workspace=dict(table_height_m=0.18), drinking=dict(
            mug=dict(handle_centre_above_bottom_m=0.150), table=dict(height_m=0.10))), z=0.263)[0]["handle height"]
        self.assertTrue(c.ok, c.value)                                              # (drinking.table over the site's)


class Overlook(unittest.TestCase):
    BOXES = dict(kind="food_boxes", detections=6, min_box_side_px=25.0, too_small=2,
                 kept_side_px=[25.5, 31.0, 28.0, 26.0])

    def look(self, events, pieces=None, files=(), log=""):
        d = mkrun("perceive", events, log=log)
        for f in files:
            (d / "perceive").mkdir(exist_ok=True)
            (d / "perceive" / f).write_text("x\n")
        t, checks, run = kit_eval.evaluate(d, "overlook", answers={} if pieces is None else dict(pieces=str(pieces)))
        return {x.name: x for x in checks}, kit_eval.verdict(checks)

    def test_pieces_against_placed(self):
        ev = [self.BOXES, dict(kind="perceived", pieces=4), dict(kind="done", command="perceive", rc=0)]
        c, ok = self.look(ev, pieces=4)
        self.assertTrue(ok, [(x.name, x.value) for x in c.values()])
        self.assertEqual(c["pieces kept"].value, "4 kept of 4 placed")
        self.assertIn("2 of 6 detection(s) under 25.0 px", c["food boxes"].value)
        self.assertIn("short side 26-31 px", c["food boxes"].value)
        c, ok = self.look(ev, pieces=6)
        self.assertFalse(ok)
        self.assertFalse(c["pieces kept"].ok)
        self.assertNotIn("pieces kept", self.look(ev)[0])                           # (not given, not asked: no row)

    def test_no_target_is_a_fail_not_silence(self):
        ev = [dict(self.BOXES, too_small=6, kept_side_px=[]), dict(kind="done", command="perceive", rc=3)]
        c, ok = self.look(ev, pieces=6, files=("no_food",), log="12:00:01.000   no food in the bowl\n")
        self.assertFalse(ok)
        self.assertFalse(c["food found"].ok)
        self.assertEqual(c["food found"].value, "0 pieces kept: no food in the bowl")
        self.assertEqual(c["pieces kept"].value, "0 kept of 6 placed")
        self.assertIn("6 of 6 detection(s) under 25.0 px", c["food boxes"].value)
        self.assertIn("none kept", c["food boxes"].value)
        c, ok = self.look([dict(kind="done", command="perceive", rc=5)], files=("food_left",))
        self.assertFalse(c["food found"].ok)                                       # (no log line: the marker file)
        self.assertIn("food_left", c["food found"].value)


class Pick(unittest.TestCase):
    def lift(self, j6):
        d = mkrun("pick-fork", [dict(kind="move", label="lift the fork", planned_s=1.0, seconds=1.0, outcome="done"),
                                dict(kind="done", command="pick-fork", rc=0)])
        q = np.zeros((5, 7))
        q[:, 5] = j6
        np.savez(d / "120000.000_arm_lift_the_fork.npz", q=q, t=np.arange(5) * 0.25)
        t, checks, run = kit_eval.evaluate(d, "pick-fork")
        return {x.name: x for x in checks}["J6 at the lift's top"]

    def test_j6_message_cannot_be_read_backwards(self):
        row = self.lift(-103.8)                                       # the designed value: 15.95 deg from the limit
        self.assertTrue(row.ok)
        self.assertIn("-110 deg or higher (less negative)", row.criterion)
        self.assertIn("-119.75", row.criterion)
        self.assertIn("9.75 deg of margin", row.criterion)
        self.assertIn("16.0 deg short of its limit (-119.75)", row.value)
        self.assertFalse(self.lift(-112.0).ok)                        # past -110, nearer the limit: FAIL
        self.assertTrue(self.lift(-110.0).ok)

    def test_old_criterion_name_still_read_when_a_site_sets_it(self):
        d = mkrun("pick-fork", [dict(kind="move", label="lift the fork", planned_s=1.0, seconds=1.0, outcome="done"),
                                dict(kind="done", command="pick-fork", rc=0)])
        q = np.zeros((5, 7))
        q[:, 5] = -112.0
        np.savez(d / "120000.000_arm_lift_the_fork.npz", q=q, t=np.arange(5) * 0.25)
        t, checks, run = kit_eval.evaluate(d, "pick-fork", withs=["pick_fork.j6_lift_max_deg=-115"])
        self.assertTrue({x.name: x for x in checks}["J6 at the lift's top"].ok)


class WristMountFrame(unittest.TestCase):
    """wrist_mount.json and the tool frame it was calibrated in: doctor says when the file does not say, or differs."""
    FILE = STATE / "wrist_mount.json"

    def setUp(self):
        self.had = self.FILE.read_bytes() if self.FILE.exists() else None

    def tearDown(self):
        os.environ["RAMMP_SET"] = "deployment.runs_dir=%s" % RUNS
        if self.had is None:
            self.FILE.unlink(missing_ok=True)
        else:
            self.FILE.write_bytes(self.had)
        C.reload()

    def write(self, **extra):
        m = json.loads(self.had) if self.had else dict(camera=str(C.cfg.profiles.camera), utensil=str(C.cfg.profiles.utensil),
                                                       camera_in_tool_m=[0.0, 0.07, -0.12], rotation_quat_xyzw=[0, 0, 1, 0],
                                                       tip_px=[1, 2], image_region_px=[1, 2, 3, 4])
        m.pop("tool_from_flange_m", None)
        self.FILE.write_text(json.dumps(dict(m, **extra)))
        C.reload()

    def test_doctor_warns_when_the_file_has_no_tool_frame(self):
        self.write()
        rc, out = quiet(kit.doctor)
        self.assertEqual(rc, 0, out)
        self.assertIn("WARN", out)
        self.assertIn("does not record which tool frame", out)
        self.assertIn("touch-off", out)

    def test_doctor_is_quiet_when_the_file_says_its_tool_frame(self):
        self.write(tool_from_flange_m=[0, 0, 0.134])
        rc, out = quiet(kit.doctor)
        self.assertNotIn("tool_from_flange_m", out)

    def test_doctor_warns_when_the_file_differs_from_the_arm_override(self):
        self.write(tool_from_flange_m=[0, 0, 0.12])
        os.environ["RAMMP_SET"] += ",arm.tool_from_flange_m=[0, 0, 0.134]"
        C.reload()
        rc, out = quiet(kit.doctor)
        self.assertEqual(rc, 0, out)
        self.assertIn("WARN wrist_mount.json records tool_from_flange_m", out)


class Drinking(unittest.TestCase):
    def tearDown(self):
        (STATE / C.KIT_FILE).unlink(missing_ok=True)
        os.environ.pop("RAMMP_DEFAULTS", None)
        C.reload()

    def test_doctor_warns_when_drinking_keys_cannot_be_checked(self):
        (STATE / C.KIT_FILE).write_text("drinking:\n  set_dwon:\n    use: true\n")
        C.reload()
        rc, out = quiet(kit.doctor)
        self.assertEqual(rc, 0, out)
        self.assertIn("drinking.* keys NOT validated", out)

    def test_doctor_checks_drinking_keys_where_its_defaults_are_loaded(self):
        f = WORK / "drinking_defaults.yaml"
        f.write_text("drinking:\n  set_down:\n    use: false\n    along_n: 2.5\n  delivery:\n    wait_open: true\n")
        os.environ["RAMMP_DEFAULTS"] = str(f)
        (STATE / C.KIT_FILE).write_text("drinking:\n  set_dwon:\n    use: true\n  delivery:\n    guard_approach: true\n")
        C.reload()
        rc, out = quiet(kit.doctor)
        self.assertEqual(rc, 1, out)
        self.assertIn("drinking.set_dwon.use is not a setting", out)
        self.assertNotIn("guard_approach", out)                         # (feeding's delivery keys go over drinking's)
        self.assertNotIn("NOT validated", out)

    def test_shipped_drink_presets_check_where_its_defaults_are_loaded(self):
        f = WORK / "drinking_defaults.yaml"
        f.write_text("drinking:\n  set_down:\n    use: false\n    touch: false\n  delivery:\n    wait_open: true\n"
                     "  lift_check:\n    use: false\n  handle:\n    z_from_table: false\n  touch_bar:\n    use: false\n"
                     "  release_check:\n    use: false\n")
        os.environ["RAMMP_DEFAULTS"] = str(f)          # (drinking's config/drinking.yaml, the keys these presets set)
        base = kit.defaults()
        for n in ("drink-guard-approach", "drink-guard-back-off", "drink-hold", "drink-sensitive", "drink-set-down",
                  "drink-touch-bar", "drink-set-down-touch", "drink-handle-z", "drink-lift-check", "drink-release-check", "all-new-off"):
            for k, v in kit.load_preset(n)["set"].items():
                self.assertIsNone(kit.check_value(k, v, base), "%s: %s" % (n, k))


class CupWalk(unittest.TestCase):
    """The cup found before a pick and after its put-down: the walk printed by kit eval drink, and kit calc cup-walk's
    correction against it."""

    def tearDown(self):
        quiet(kit.revert, True)
        (STATE / C.KIT_FILE).unlink(missing_ok=True)
        C.reload()
        for d in RUNS.glob("20261211_07*"):
            shutil.rmtree(d)

    @staticmethod
    def found(name, p, yaw_deg):
        d = RUNS / ("20261211_07%s_%s" % (name, "drink_find_handle"))
        (d / "find").mkdir(parents=True)
        (d / "session.json").write_text(json.dumps(dict(what="drink_find_handle")))
        (d / "events.jsonl").write_text(json.dumps(dict(kind="done", command="find-handle", rc=0)) + "\n")
        n = np.radians(yaw_deg)
        z = np.array([np.cos(n), np.sin(n), 0.0])
        R = np.stack([[0.0, 0.0, 1.0], np.cross(z, [0.0, 0.0, 1.0]), z], 1)
        (d / "find" / "handle.json").write_text(json.dumps(dict(handle=dict(p=list(p), R=R.tolist()))))
        return d

    def test_the_walk_and_its_correction(self):
        self.found("0000", [0.60, -0.10, 0.25], 170.0)
        after = self.found("0100", [0.618, -0.085, 0.25], 155.0)          # (18 mm +x, 15 mm +y, turned -15 deg)
        rows = [x for x in kit_eval.walk_checks(kit_eval.Run.load(after))]
        self.assertEqual(len(rows), 1)
        self.assertIn("the handle 23 mm (+18, +15), turned -15.0 deg", rows[0].value)
        rc, out = quiet(kit_calc.cup_walk, self.args(runs=None, n=6, max_m=0.06, max_deg=30.0))
        self.assertEqual(rc, 0, out)
        self.assertEqual(C.cfg.get("drinking.set_down.yaw_back_deg"), 15.0)
        self.assertEqual(list(C.cfg.get("drinking.set_down.offset_m")), [-0.018, -0.015])
        self.found("0200", [0.70, 0.0, 0.25], 155.0)                       # (moved by hand: refused)
        rc, out = quiet(kit_calc.cup_walk, self.args(runs=None, n=6, max_m=0.06, max_deg=30.0))
        self.assertEqual(rc, 1)
        self.assertIn("not proposed", out)

    def args(self, **kw):
        import argparse
        return argparse.Namespace(**dict(dict(yes=True), **kw))


class SiteSet(unittest.TestCase):
    def tearDown(self):
        quiet(kit.revert, True)
        (STATE / "local.yaml").write_text(LOCAL)
        for b in STATE.glob("local.yaml.bak_*"):
            b.unlink()
        C.reload()

    def test_warns_when_the_kit_layer_overrides_the_key(self):
        from rammp_feeding import site
        quiet(kit.apply_change, kit.resolve(["site-t18"], ["E=0.53"], []), "site-t18")
        rc, out = quiet(site.main, ["set", "--table-z", "0.25", "--feed-stop", "0.08"])
        self.assertEqual(rc, 0, out)
        self.assertIn("WARNING: workspace.table_height_m is also set by the kit layer (preset site-t18", out)
        self.assertIn("rammp kit revert", out)
        self.assertNotIn("delivery.stop_m is also set", out)          # (a key the layer leaves alone: no warning)

    def test_no_warning_without_a_layer(self):
        from rammp_feeding import site
        rc, out = quiet(site.main, ["set", "--table-z", "0.25"])
        self.assertNotIn("WARNING", out)

    def test_layer_key_set_by_hand_names_no_preset(self):
        from rammp_feeding import site
        quiet(kit.apply_change, kit.resolve([], [], ["delivery.stop_m=0.07"]), "x")
        rc, out = quiet(site.main, ["set", "--feed-stop", "0.08"])
        self.assertIn("delivery.stop_m is also set by the kit layer (no shipped preset", out)


if __name__ == "__main__":
    try:
        unittest.main(verbosity=1)
    finally:
        shutil.rmtree(WORK, ignore_errors=True)
