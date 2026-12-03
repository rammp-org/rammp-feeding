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

    def test_refusals(self):
        before = files(STATE)
        for extra in (["delivery.guard_aproach=true"], ["delivery.guard_approach=yes please"],
                      ["utensil.pick.finder=green"], ["motion.free_space.retime.carrying_dps=fast"]):
            ok, out = quiet(kit.apply_change, kit.resolve([], [], extra), "bad")
            self.assertFalse(ok, extra)
            self.assertIn("REFUSED", out)
        self.assertEqual(files(STATE), before)
        self.assertFalse((STATE / C.KIT_FILE).exists())

    def test_placeholders_and_clear(self):
        quiet(kit.apply_change, kit.resolve(["site-t18"], ["E=0.52"], []), "site-t18")
        self.assertEqual(C.cfg.workspace.table_extent_m["x"], [0.52, 1.0])
        self.assertEqual(C.cfg.workspace.table_extent_m["y"], [-0.60, 0.40])     # (local.yaml's, kept)
        self.assertEqual(C.cfg.utensil.pick.lift_m, 0.12)
        self.assertEqual(C.cfg.utensil.pick.look_offset_m, [-0.0054, -0.0071, 0.0])
        with self.assertRaises(SystemExit):
            kit.resolve(["site-t18"], [], []) if not sys.stdin.isatty() else (_ for _ in ()).throw(SystemExit)
        quiet(kit.clear, True)
        self.assertEqual(C.cfg.workspace.table_height_m, 0.28)
        quiet(kit.revert)                                  # (the clear itself undone)
        self.assertEqual(C.cfg.workspace.table_height_m, 0.18)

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
            d = RUNS / ("20261210_09%02d00_state" % i)
            d.mkdir(parents=True, exist_ok=True)
            T_noisy = T_believed + rng.normal(0, 0.0005, 3)
            (d / "session.json").write_text(json.dumps(dict(what="state")))
            (d / "events.jsonl").write_text(json.dumps(dict(kind="at", name="now", joints=list(q or [0] * 7),
                                                            tool=T_noisy.tolist(), rot=R.tolist(),
                                                            tool_from_flange=[0, 0, 0.134])) + "\n")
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
        self.assertEqual(got["spec"].holder_lift_m, 0.12)              # the site's lift, not the dataclass's 0.07
        self.assertEqual(got["spec"].table_z, 0.18)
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


if __name__ == "__main__":
    try:
        unittest.main(verbosity=1)
    finally:
        shutil.rmtree(WORK, ignore_errors=True)
