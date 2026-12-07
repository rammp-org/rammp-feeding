import json, sys
d = json.load(open(sys.argv[1]))
print("wall", d["wall_s"], "load", d.get("load_s"))
for c in d.get("carried", []): print("  carry", c)
for a in d["actions"]:
    print("==", a["action"], a["seconds"], "s result", a["result"], "end_valid", a["end_valid"], a["end_why"][:200], "held", a["held"])
    if a["error"]:
        print("ERR", a["error"]["code"], a["error"]["message"][:500]); print(a["error"]["trace"][-900:])
    for c in a["planner_calls"]:
        if not c["success"] or c["seconds"] > 1.0:
            print("  plan", c["kind"], c["status"], c["seconds"], c["error"][:250])
    print("  plans", len(a["planner_calls"]), "fails", sum(not c["success"] for c in a["planner_calls"]))
for s in d["screen"]:
    if s["kind"] in ("error", "ask", "done"):
        print("  screen", s["kind"], s["text"][:200], s["buttons"])
