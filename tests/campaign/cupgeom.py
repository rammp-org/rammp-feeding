"""The carried cup's model relative to the handle point and the tool, for the site's mug values and a corrected set."""
import json, os, shutil, sys, tempfile
from pathlib import Path
import numpy as np
W = Path(tempfile.mkdtemp()); S = W / "state"
shutil.copytree("/w/robot-config-1207/feeding_state", S, ignore=shutil.ignore_patterns("dev", "dev_staged", "*.bak*", "kit"))
os.environ.update(RAMMP_STATE_DIR=str(S), RAMMP_SET=sys.argv[1] if len(sys.argv) > 1 else "")
sys.path[:0] = [os.environ["DRINKING_SRC"], "/w/feed-fix"]
import rammp_drinking.config  # noqa
from rammp_drinking.config import D
from rammp_drinking.handle import handle_in_tool, nominal
from rammp_drinking.mug import Mug, cup_axis
M = D().mug
X = handle_in_tool(nominal())
up_t = X[:3, :3] @ np.array([1.0, 0, 0])                 # the handle's x (up) in the tool frame
p_t = X[:3, 3]
m = Mug(None, 0.168)
sp = np.asarray(m._spheres)
al = (sp[:, :3] - p_t) @ up_t
print("mug", dict(M.items()) if hasattr(M, "items") else M)
print("handle point in tool %s, up in tool %s" % (p_t.round(4), up_t.round(3)))
print("model cup from %.3f to %.3f along up from the handle point (spheres r %.4f)" % ((al - sp[:, 3]).min(), (al + sp[:, 3]).max(), sp[0, 3]))
print("tip_in_tool %s: %.3f above the handle point, %.3f across from the cup's axis" % (
    np.asarray(M.tip_in_tool_m), (np.asarray(M.tip_in_tool_m) - p_t) @ up_t,
    np.linalg.norm(np.cross(np.asarray(M.tip_in_tool_m) - (p_t + X[:3, :3] @ np.asarray(M.handle_to_axis_m)), up_t))))
print("reach (across, below, above) of the tool origin:", np.round(m.reach(), 3), "hang", round(m.hang_m(), 3))
ax = p_t + X[:3, :3] @ np.asarray(M.handle_to_axis_m, float)
print("cup axis in tool (at the handle point's height): %s; tip - axis = %s" % (ax.round(4), (np.asarray(M.tip_in_tool_m) - ax).round(4)))
print("X rot\n", X[:3, :3].round(3))
