"""The demo's interleavings: feeding and drinking run one after the other on one arm and one state folder, as the two
engines do on the robot (two processes sharing /config): each step is harness.py or harness_drink.py started from the
joints and the state the step before left (state_as_is, start_q, state_out).

    DRINKING_SRC=... python3 tests/campaign/chain.py LAYOUT.json OUT.json

LAYOUT.json: a feeding layout and a drink layout in one (holder, bowl, handle_p, ...), and "chain": steps separated by
" | ", each "feed:FLOW", "drink:FLOW" (as the harnesses' own flows) or "mark:fork_held" (the fork's state set held, as
after a meal that ended with the fork in the gripper); a step ending "!CODE" expects its first action refused with that
error code and the arm not moved. OUT.json: every step's own result, and ok (every step as expected, the last step
leaving nothing held).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAYOUT = json.loads(Path(sys.argv[1]).read_text())
OUT = Path(sys.argv[2])
WORK = Path(tempfile.mkdtemp(prefix="campaign_chain_"))


def main() -> int:
    t0 = time.time()
    state = WORK / "state0"
    shutil.copytree(LAYOUT["state"], state, ignore=shutil.ignore_patterns(
        "dev", "dev_staged", "*.bak*", "kit", "runs", "utensil_state.json", "scene_state.json", "fakes_state.json",
        "drink_state.json", "pick_hole_now.json"))
    q, steps, ok = None, [], True
    for k, spec in enumerate(s.strip() for s in LAYOUT["chain"].split("|")):
        spec, _, expect = spec.partition("!")
        kind, _, flow = spec.partition(":")
        if kind == "mark":
            f = state / "utensil_state.json"
            st = json.loads(f.read_text()) if f.exists() else {}
            st.update(holding=True, t=time.time())
            f.write_text(json.dumps(st))
            steps.append(dict(step=spec, ok=True))
            continue
        nxt = WORK / ("state%d" % (k + 1))
        sub = dict(LAYOUT, flow=flow, state=str(state), state_as_is=k > 0, state_out=str(nxt),
                   name="%s_%d" % (LAYOUT.get("name", "chain"), k))
        sub.pop("chain", None)
        if q is not None:
            sub.update(start_q=q, start_jitter_deg=0.0)
        lay, res = WORK / ("step%d.json" % k), WORK / ("step%d_out.json" % k)
        lay.write_text(json.dumps(sub))
        script = HERE / ("harness.py" if kind == "feed" else "harness_drink.py")
        p = subprocess.run([sys.executable, "-W", "ignore", str(script), str(lay), str(res)], capture_output=True,
                           text=True)
        if not res.exists():
            steps.append(dict(step=spec, ok=False, crash=(p.stdout + p.stderr)[-3000:]))
            ok = False
            break
        r = json.loads(res.read_text())
        runlog = res.with_suffix(".runlog.txt")
        acts = r["actions"]
        errs = [a for a in acts if a["error"]]
        moved = bool(acts) and q is not None and max(abs(a - b) for a, b in zip(acts[0]["end_joints"], q)) > 0.05
        if expect:
            good = bool(errs) and errs[0]["error"]["code"] == expect and errs[0] is acts[0] and not moved
        else:
            good = not errs
        steps.append(dict(step=spec + ("!" + expect if expect else ""), ok=good, actions=acts,
                          runlog=runlog.read_text()[-20000:] if runlog.exists() else ""))
        ok = ok and good
        q = acts[-1]["end_joints"] if acts else q
        if nxt.exists():
            state = nxt
        if not good:
            break
    out = dict(layout=LAYOUT, steps=steps, ok=ok, wall_s=round(time.time() - t0, 1))
    OUT.write_text(json.dumps(out, default=str))
    shutil.rmtree(WORK, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
