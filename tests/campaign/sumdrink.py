import json, sys, re
from pathlib import Path
from collections import Counter
sys.path.insert(0, str(Path(__file__).parent)); from summarize import classify
for o in sys.argv[1:]:
    n = ok = 0; cls = Counter(); codes = Counter(); ung = 0; ung_runs = 0; gaps = []; ung_gaps = []; stuck = []; bad = []
    for p in sorted(Path(o).glob("*.json")):
        d = json.loads(p.read_text()); n += 1
        good = all(a["error"] is None for a in d["actions"]) and not d["actions"][-1]["held"]
        ok += good
        for a in d["actions"]:
            cls.update(set(classify(c["status"] + " " + c["error"]) for c in a["planner_calls"] if not c["success"]))
            if a["error"]: codes[(a["action"], a["error"]["code"])] += 1
        u = [c for c in d["carried"] if not c["grown"]]
        ung += len(u); ung_runs += bool(u)
        gaps += [c["shaft_gap_m"] for c in d["carried"] if c["shaft_gap_m"] is not None]
        ung_gaps += [c["shaft_gap_m"] for c in u if c["shaft_gap_m"] is not None]
        refused_ungrown = [c for c in u if not c["planned"]]
        if refused_ungrown: stuck.append((d["layout"]["name"], [c["label"] for c in refused_ungrown]))
        if not good:
            last = [a for a in d["actions"] if a["error"]]
            bad.append((d["layout"]["name"], [(a["action"], a["error"]["code"], a["error"]["message"][:120], "held" if a["held"] else "") for a in last]))
    print("== %s: %d/%d full flows; refusal classes: %s; failures: %s" % (o, ok, n, dict(cls), dict(codes)))
    print("   ungrown carries %d in %d runs; ungrown plans refused too: %s" % (ung, ung_runs, stuck))
    if gaps: print("   cup-to-fork-shaft min over all carried paths %.0f mm; over ungrown paths %s" % (1000*min(gaps), "%.0f mm" % (1000*min(ung_gaps)) if ung_gaps else "-"))
    for b in bad: print("  ", b)
