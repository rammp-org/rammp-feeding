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


if __name__ == "__main__":
    unittest.main()
