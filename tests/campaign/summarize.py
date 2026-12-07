"""summarize.py OUT_DIR...: per run the outcome and every planner refusal, classified."""
import json, re, sys
from pathlib import Path
from collections import Counter

def classify(err):
    e = err or ""
    if "INVALID_START_STATE_WORLD_COLLISION" in e:
        m = re.search(r"start collides with ([a-z_0-9]+)", e); return "start_collision:" + (m.group(1) if m else "?")
    if "INVALID_START_STATE_SELF" in e: return "start_self_collision"
    if "JOINT_LIMIT" in e or "LIMIT_MARGIN" in e: return "joint_limit"
    if "IK_FAIL" in e: return "ik_fail"
    if "LIBRARY_VALIDATION_FAILED" in e: return "post_validation:" + ("accel" if "acceleration" in e else "other")
    if "TRAJOPT_FAIL" in e or "GRAPH" in e: return "trajopt/graph_fail"
    if "planner busy" in e: return "busy"
    return "other:" + e[:60]

def run(p):
    d = json.loads(p.read_text())
    rows = []
    for a in d["actions"]:
        fails = [classify(c["status"] + " " + c["error"]) for c in a["planner_calls"] if not c["success"]]
        slow = [c for c in a["planner_calls"] if c["seconds"] > 3.0]
        code = (a["error"] or {}).get("code")
        msg = (a["error"] or {}).get("message", "")
        ok = a["error"] is None
        rows.append(dict(action=a["action"], ok=ok, code=code, msg=msg[:200], fails=fails, slow=len(slow),
                         held=a["held"], end_valid=a["end_valid"], result=a["result"],
                         searches=[e for e in a["events"] if e.get("kind") in ("way_in",) and e.get("seconds", 0) > 3]))
    return d["layout"], rows

if __name__ == "__main__":
    for o in sys.argv[1:]:
        tot, okn, cls, codes = 0, 0, Counter(), Counter()
        bad = []
        for p in sorted(Path(o).glob("*.json")):
            lay, rows = run(p)
            tot += 1
            r = rows[-1]
            good = all(x["ok"] for x in rows) and (rows[-1]["result"] or {}).get("bites", 3) >= 3
            okn += good
            for x in rows:
                cls.update(set(x["fails"]))
                if not x["ok"]: codes[x["code"]] += 1
            if not good:
                bad.append((lay["name"], [(x["code"], x["msg"][:110], x["held"], x["end_valid"]) for x in rows if not x["ok"]] or [rows[-1]["result"]]))
        print("== %s: %d/%d full meals; refusal classes (runs): %s; action failures: %s" % (o, okn, tot, dict(cls), dict(codes)))
        for b in bad: print("  ", b)
