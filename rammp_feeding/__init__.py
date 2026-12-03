"""Robot-assisted feeding on the RAMMP Kinova Gen3 (rammp_feeding.cli: the rammp command).

The development overlay (docs/session-kit.md): where <state_dir>/dev/rammp_feeding/ holds this package's source
(RAMMP_DEV_DIR overrides <state_dir>/dev; state_dir is RAMMP_STATE_DIR, else /config), every module of the package is
imported from there instead of the installed one -- the node and the rammp command alike, the next time each starts.
No such folder (always, unless someone made it): nothing changes. In use, it says so on stderr at every start, in the
node's log, in `rammp check` (a FAIL row) and in every run record's session.json, so nobody demos on it by accident.
Off: `rammp-dev off` on the robot (the folder moved aside), then the node restarted.
"""

import json as _json
import os as _os
import sys as _sys

DEV = None          # the overlay in use: {"dir": ..., and its DEV_INFO.json (what was pushed, from where, when)}; or None


def _dev_overlay():
    root = _os.environ.get("RAMMP_DEV_DIR") or _os.path.join(_os.environ.get("RAMMP_STATE_DIR") or "/config", "dev")
    pkg = _os.path.join(root, "rammp_feeding")
    try:
        if _os.environ.get("RAMMP_NO_DEV") or not _os.path.isfile(_os.path.join(pkg, "config.py")):
            return None
        if _os.path.realpath(pkg) == _os.path.realpath(_os.path.dirname(__file__)):
            return None
    except OSError:
        return None
    __path__.insert(0, pkg)                         # noqa: F821  (the package's own search path: the overlay first)
    info = {}
    try:
        with open(_os.path.join(root, "DEV_INFO.json")) as f:
            info = _json.load(f)
    except (OSError, ValueError):
        pass
    _sys.stderr.write("!!! rammp_feeding: DEVELOPMENT CODE from %s (%s) -- not the published image; `rammp-dev off` "
                      "returns to it\n" % (pkg, ", ".join("%s %s" % kv for kv in sorted(info.items())) or "no DEV_INFO.json"))
    return dict(info, dir=pkg)


DEV = _dev_overlay()
