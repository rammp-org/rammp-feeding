import json, sys, time
import numpy as np
sys.path[:0] = ["/w/rammp-feeding/tests/campaign", "/w/rammp-feeding"]
from harness_stubs import Planner
p = Planner("/config/robot/curobo/planner.yaml", "/w/rammp-feeding/tests/arm_flatbot.urdf")
rng = np.random.default_rng(0)
for line in open("/w/campaign/accel_cases.jsonl"):
    c = json.loads(line); s, g = np.array(c["start"]), np.array(c["goal"])
    def ok(goal, start=s):
        r = p.p.plan_to_joints(list(np.radians(goal)), start=list(np.radians(start)))
        return bool(r.success), str(r.status), (r.error or "")[:60]
    base = ok(g); again = ok(g)
    nud = [ok(g + rng.normal(0, 0.3, 7))[0] for _ in range(10)]
    nud1 = [ok(g + rng.normal(0, 1.0, 7))[0] for _ in range(10)]
    # a via point: a quarter of the way, then on
    via = s + 0.5 * (g - s)
    v1 = ok(via); v2 = ok(g, via) if v1[0] else (False, "", "")
    print(c["t"], "max step %.1f deg" % np.abs(g - s).max(), "| plain", base[0], base[2][:45], "| again same:", again == base,
          "| goal nudged 0.3deg ok %d/10, 1deg ok %d/10" % (sum(nud), sum(nud1)), "| via midpoint", v1[0] and v2[0])
