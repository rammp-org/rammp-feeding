#!/usr/bin/env python3
"""Labels for the tines' crops a meal logged (food_check.log_crops, 0.8.14+), from the engine's own steps -- no hand
labelling. One or more meal run directories in, one JSON list out:

    python3 tools/forkfood/fork_crops_labels.py RUNS/20261208_*_meal --out labels.json [--test-meals 2]

Each meal's <run>/fork_crops.jsonl line has the step then (the engine's step(), deliver.swing / present / bite /
retract, "delivered" with deliver's result "rc N (after)") and holding (the engine's belief). The label of a crop:

  empty  the fork picked, before the stab (locate / detect / perceive / over, holding false); after a felt bite
         (deliver.retract of a delivery that ended rc 0, not early; then holding false)
  food   from the stab to the bite: deliver.swing / present / approach, deliver.bite up to 1.5 s before its end, the
         retract of a delivery that ended rc 4 (no bite) or 7 (no open mouth), and any later step with holding true
  drop   acquire (the stab itself); 1 s round every step change; a delivery that stopped (rc 8) or a bite taken
         early (early_bite: whether the food left is the question); holding null; anything else

"confirmed": a food crop whose delivery ended in a felt bite (a missed stab leaves holding true with an empty fork:
those deliveries end rc 4 or with the user's answer, so they are not confirmed). Use confirmed food for training if in
doubt. "face": in a delivery where the engine saw a face (approach_goal or open_wait events), True; a delivery
without, False; outside deliveries, null. "pose": bowl (at or round food_detect_start), delivery (present, approach, bite), transit (swing, retract).
Human labels (0.8.16+, delivery.label.use: data meals): events.jsonl's bite_label events are a person's answer after
each delivery (what: real_bite / false_bite / took_it / touched_not_taken / nothing_touched / did_not_bite / bit_missed
/ touched / got_it / unlabelled; fork: food_on / fork_empty / unlabelled, with t_asked). Where one exists it should
win over the step guesses above for that delivery: fork food_on -> food, fork_empty -> empty for the delivery's
retract crops and the bowl crops up to the next step change, and confirmed true (not yet read here).
"split": whole meals go to test or train (--test-meals: the last N meals by time to test), never a meal on both sides.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

BOWL = {"setup", "pick_up_fork", "locate", "detect", "perceive", "over", "delivered", "wait_tap"}
DELIVERY = {"deliver.present", "deliver.look", "deliver.approach", "deliver.bite"}
TRANSIT = {"deliver.swing", "deliver.retract"}
EDGE_S, BITE_END_S = 1.0, 1.5


def _lines(p: Path) -> list[dict]:
    out = []
    if p.exists():
        for l in p.read_text().splitlines():
            try:
                out.append(json.loads(l))
            except ValueError:
                pass
    return out


def label_meal(run: Path) -> list[dict]:
    crops = _lines(run / "fork_crops.jsonl")
    events = _lines(run / "events.jsonl")
    early = [e["t"] for e in events if e.get("kind") == "early_bite"]
    if not crops:
        return []
    # the step runs: (step, start t, end t, index range)
    runs, i = [], 0
    while i < len(crops):
        j = i
        while j + 1 < len(crops) and crops[j + 1].get("step") == crops[i].get("step"):
            j += 1
        runs.append(dict(step=crops[i].get("step"), t0=crops[i]["t"], t1=crops[j]["t"], i=i, j=j,
                         message=crops[i].get("message")))
        i = j + 1
    # each delivery's outcome: the "delivered" run that follows its deliver.* runs
    outcome = {}
    for k, r in enumerate(runs):
        if (r["step"] or "").startswith("deliver."):
            for r2 in runs[k + 1:]:
                if r2["step"] == "delivered":
                    m = re.match(r"rc (\d+)(?: \((\w+)\))?", r2.get("message") or "")
                    outcome[k] = (int(m.group(1)), m.group(2)) if m else (None, None)
                    break
                if not (r2["step"] or "").startswith("deliver."):
                    break
    # each delivery's window (its first deliver.* run to its "delivered"): a face seen in it -- the engine measured a
    # mouth (approach_goal) or waited on one open (open_wait) -- tags its crops face: True (False: none seen)
    windows, k = [], 0
    while k < len(runs):
        if (runs[k]["step"] or "").startswith("deliver."):
            j = k
            while j + 1 < len(runs) and (runs[j + 1]["step"] or "").startswith("deliver."):
                j += 1
            t_end = runs[j + 1]["t0"] if j + 1 < len(runs) else runs[j]["t1"] + 1
            seen = any(e.get("kind") in ("approach_goal", "open_wait") and runs[k]["t0"] - 1 <= e.get("t", -1) <= t_end
                       for e in events)
            windows.append((k, j, seen))
            k = j + 1
        else:
            k += 1
    face_of = {i: seen for k0, j0, seen in windows for i in range(k0, j0 + 1)}
    out = []
    changes = [r["t0"] for r in runs[1:]]
    for k, r in enumerate(runs):
        rc, after = outcome.get(k, (None, None))
        for c in crops[r["i"]:r["j"] + 1]:
            t, h, s = c["t"], c.get("holding"), r["step"] or ""
            lab, why, conf = "drop", "", False
            if any(abs(t - tc) < EDGE_S for tc in changes):
                why = "step change"
            elif s == "acquire":
                why = "the stab"
            elif s.startswith("deliver."):
                if any(te - 1.0 <= t for te in early) and after == "early_bite":
                    why = "early bite"
                elif rc == 8 or after == "early_bite" or rc is None:
                    why = "stopped or not known (rc %s)" % rc
                elif s == "deliver.retract":
                    lab = "empty" if rc == 0 else "food" if rc in (4, 7) else "drop"
                elif s == "deliver.bite" and t > r["t1"] - BITE_END_S:
                    why = "the bite's end"
                else:
                    lab, conf = "food", rc == 0
            elif h is True:
                lab = "food"
            elif h is False:
                lab = "empty"
            else:
                why = "holding not known"
            pose = "delivery" if s in DELIVERY else "transit" if s in TRANSIT else "bowl" if s in BOWL else "other"
            out.append(dict(file=str(run / "fork_crops" / c["file"]), meal=run.name, t=t, step=s, label=lab,
                            pose=pose, confirmed=conf, why=why, q=c.get("q"), face=face_of.get(k)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--test-meals", type=int, default=0, help="the last N meals (by name) to the test split")
    a = ap.parse_args(argv)
    meals = sorted(r for r in a.runs if (r / "fork_crops.jsonl").exists())
    test = set(m.name for m in meals[len(meals) - a.test_meals:]) if a.test_meals else set()
    allc = []
    for m in meals:
        for c in label_meal(m):
            c["split"] = "test" if m.name in test else "train"
            allc.append(c)
    a.out.write_text(json.dumps(allc, indent=0))
    from collections import Counter
    n = Counter((c["split"], c["pose"] + ("+face" if c.get("face") else ""), c["label"]) for c in allc)
    print("%d meals, %d crops -> %s" % (len(meals), len(allc), a.out))
    for k in sorted(n):
        print("  %-5s %-8s %-5s %d" % (*k, n[k]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
