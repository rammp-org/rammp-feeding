"""tools/forkfood/fork_crops_labels.py on a made-up meal's fork_crops.jsonl: empty before the stab, the stab dropped,
food through the delivery, empty after a felt bite, food kept after no bite, the stopped delivery dropped, 1 s round
each step change dropped, whole meals to test or train. (python3 tests/unit_fork_crops_labels.py)"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "forkfood"))
import fork_crops_labels as fl  # noqa: E402


def meal(d: Path, steps, events=()):
    """steps: (step, message, holding, seconds) runs at 2 Hz."""
    d.mkdir(parents=True)
    (d / "fork_crops").mkdir()
    t, n, lines = 1000.0, 0, []
    for step, msg, h, secs in steps:
        for _ in range(int(secs * 2)):
            lines.append(dict(file="%05d.jpg" % n, t=t, q=[0.0] * 7, step=step, message=msg, holding=h))
            t += 0.5
            n += 1
    (d / "fork_crops.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    (d / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return lines


class Labels(unittest.TestCase):
    def test_a_meal(self):
        root = Path(tempfile.mkdtemp())
        meal(root / "20261208_100000_meal", [
            ("detect", "Looking at the bowl", False, 5), ("perceive", "Finding the food", False, 3),
            ("acquire", "Picking up the food", False, 4),
            ("deliver.swing", "Bringing the food over", True, 3), ("deliver.present", "Waiting", True, 6),
            ("deliver.bite", "Waiting for the bite", True, 6), ("deliver.retract", "Going back", True, 4),
            ("delivered", "rc 0", False, 6),                               # a felt bite
            ("perceive", "Finding the food", False, 3), ("acquire", "Picking up", False, 4),
            ("deliver.swing", "x", True, 3), ("deliver.present", "x", True, 4), ("deliver.bite", "x", True, 5),
            ("deliver.retract", "x", True, 4), ("delivered", "rc 4 (no_bite)", True, 4),   # no bite: still on
            ("deliver.swing", "x", True, 3), ("deliver.present", "x", True, 4), ("deliver.retract", "x", True, 4),
            ("delivered", "rc 8 (presentation_refused)", None, 4)],                # stopped: not known
            events=[dict(kind="approach_goal", t=1022.0)])                   # (a mouth measured: the first delivery)
        meal(root / "20261208_110000_meal", [("detect", "x", False, 4)])
        out = root / "labels.json"
        fl.main([str(p) for p in sorted(root.glob("*_meal"))] + ["--out", str(out), "--test-meals", "1"])
        L = json.loads(out.read_text())
        a = [c for c in L if c["meal"] == "20261208_100000_meal"]
        by = lambda step: [c["label"] for c in a if c["step"] == step]
        self.assertTrue(set(by("acquire")) == {"drop"})
        first = a[:16]                                                  # detect + perceive
        self.assertEqual({c["label"] for c in first if not c["why"]}, {"empty"})
        swing1 = [c for c in a if c["step"] == "deliver.swing"][:6]
        self.assertIn("food", {c["label"] for c in swing1})
        present1 = [c for c in a if c["step"] == "deliver.present"][:12]
        self.assertTrue(all(c["confirmed"] for c in present1 if c["label"] == "food"))
        self.assertEqual({c["pose"] for c in present1}, {"delivery"})
        self.assertEqual({c["face"] for c in present1}, {True})
        self.assertEqual({c["face"] for c in a if c["step"] == "deliver.present"} - {True}, {False})
        self.assertIsNone(first[0]["face"])
        retract = [c for c in a if c["step"] == "deliver.retract"]
        self.assertEqual({c["label"] for c in retract[:8] if not c["why"]}, {"empty"})          # after the felt bite
        self.assertEqual({c["label"] for c in retract[8:16] if not c["why"]}, {"food"})         # no bite: still on
        self.assertEqual({c["label"] for c in retract[16:]}, {"drop"})                          # stopped
        bite1 = [c for c in a if c["step"] == "deliver.bite"][:12]
        self.assertEqual(bite1[-1]["label"], "drop")                    # the bite's last 1.5 s
        self.assertTrue(all(c["label"] == "drop" for c in a if any(abs(c["t"] - t) < 1.0 for t in (1005.0,))))
        delivered = [c for c in a if c["step"] == "delivered"]
        self.assertEqual({c["label"] for c in delivered[:12] if not c["why"]}, {"empty"})
        self.assertEqual({c["label"] for c in delivered[-8:]}, {"drop"})  # holding not known
        self.assertEqual({c["split"] for c in a}, {"train"})
        self.assertEqual({c["split"] for c in L if c["meal"] == "20261208_110000_meal"}, {"test"})

    def test_the_persons_labels_win(self):
        """bite_label / bite_choice and truth.json: food until the lips, the bite dropped, empty after it (truth); a
        fork empty with no truth: dropped until the back-off (it may never have had food); food_on: food throughout;
        unlabelled then "same": food."""
        root = Path(tempfile.mkdtemp())
        steps = [("perceive", "x", False, 2), ("acquire", "x", False, 2), ("deliver.swing", "x", True, 3),
                 ("deliver.present", "x", True, 3), ("deliver.bite", "x", True, 6), ("deliver.retract", "x", True, 3),
                 ("delivered", "rc 0", False, 2),
                 ("acquire", "x", False, 2), ("deliver.swing", "x", True, 3), ("deliver.present", "x", True, 3),
                 ("deliver.retract", "x", True, 3), ("delivered", "rc 0 (early_bite)", False, 3),
                 ("acquire", "x", False, 2), ("deliver.swing", "x", True, 3), ("deliver.retract", "x", True, 3),
                 ("delivered", "rc 0 (early_bite)", True, 3)]
        # times (2 Hz from t=1000): delivery 1 swing 1004, presented 1007, bite 1010, retract 1016, delivered 1019;
        # the stab 1021; delivery 2 swing 1023, retract 1029, delivered 1032; the stab 1035; delivery 3 swing 1037
        ev = [dict(kind="bite_label", t=1020.0, fork="fork_empty", what="real_bite", t_asked=1019.0,
                   delivery=dict(t_start=1004.0, t_presented=1007.0, t_back_off=1016.0)),
              dict(kind="bite_label", t=1032.0, fork="fork_empty", what="touched_not_taken", t_asked=1032.0,
                   delivery=dict(t_start=1023.0, t_back_off=1029.0)),
              dict(kind="bite_label", t=1042.0, fork=None, what="unlabelled", t_asked=1042.0,
                   delivery=dict(t_start=1037.0, t_back_off=1040.0)),
              dict(kind="bite_choice", t=1042.5, button="same")]
        meal(root / "20261208_120000_meal", steps, events=ev)
        truth = root / "truth.json"
        truth.write_text(json.dumps({"20261208_120000_meal/1007.000": {"before": 1.0, "gone": 2.0}}))
        out = root / "l.json"
        fl.main([str(root / "20261208_120000_meal"), "--out", str(out), "--truth", str(truth)])
        L = {c["t"]: c for c in json.loads(out.read_text())}
        self.assertEqual((L[1007.5]["label"], L[1008.5]["label"], L[1009.5]["label"]), ("food", "drop", "empty"))
        self.assertTrue(L[1007.5]["human"] and L[1007.5]["confirmed"])
        self.assertEqual(L[1004.5]["label"], "food")                  # (the swing, before presenting)
        self.assertEqual(L[1019.0]["label"], "empty")                 # (back over the bowl, until the next stab)
        self.assertEqual(L[1024.0]["label"], "drop")                  # (fork empty, no truth: before the back-off)
        self.assertEqual(L[1032.0]["label"], "empty")
        self.assertEqual(L[1038.0]["label"], "food")                  # (unlabelled, then "same")
        self.assertEqual(L[1035.5]["label"], "drop")                  # (the stab is never relabelled)

    def test_truth_an_empty_stab_and_the_lift(self):
        """truth.json keyed by a delivery's t_start: "empty" (an empty stab carried to the face) labels it empty from the
        lift on, the stab's last second too (pose "lift", as the swing's first second); "food_until_s": food from the
        lift, the bite dropped, empty after."""
        root = Path(tempfile.mkdtemp())
        steps = [("acquire", "x", False, 4), ("deliver.swing", "x", True, 4), ("deliver.present", "x", True, 4),
                 ("deliver.retract", "x", True, 3), ("delivered", "rc 0", False, 2),
                 ("acquire", "x", False, 4), ("deliver.swing", "x", True, 4), ("deliver.present", "x", True, 4),
                 ("deliver.retract", "x", True, 3), ("delivered", "rc 0", False, 2)]
        # delivery 1: acquire 1000-1003.5, swing 1004; delivery 2: acquire 1017-1020.5, swing 1021
        ev = [dict(kind="bite_label", t=1016.0, fork="fork_empty", what="real_bite", t_asked=1015.0,
                   delivery=dict(t_start=1004.0, t_presented=1008.0, t_back_off=1011.5)),
              dict(kind="bite_label", t=1033.0, fork=None, what="unlabelled", t_asked=1032.0,
                   delivery=dict(t_start=1021.0, t_presented=1025.0, t_back_off=1028.5))]
        meal(root / "20261208_130000_meal", steps, events=ev)
        truth = root / "t.json"
        truth.write_text(json.dumps({"20261208_130000_meal/1004.000": {"food_until_s": 6.0},
                                     "20261208_130000_meal/1021.000": {"empty": True}}))
        out = root / "l.json"
        fl.main([str(root / "20261208_130000_meal"), "--out", str(out), "--truth", str(truth)])
        L = {c["t"]: c for c in json.loads(out.read_text())}
        self.assertEqual((L[1003.5]["label"], L[1003.5]["pose"]), ("food", "lift"))       # (the stab's last second)
        self.assertEqual(L[1002.5]["label"], "drop")                                       # (the stab before it)
        self.assertEqual((L[1004.5]["label"], L[1004.5]["pose"]), ("food", "lift"))
        self.assertEqual(L[1009.5]["label"], "food")
        self.assertEqual(L[1011.0]["label"], "drop")
        self.assertEqual(L[1013.0]["label"], "empty")
        self.assertEqual((L[1020.5]["label"], L[1020.5]["pose"]), ("empty", "lift"))      # (an empty stab)
        self.assertEqual(L[1026.0]["label"], "empty")


if __name__ == "__main__":
    unittest.main()
