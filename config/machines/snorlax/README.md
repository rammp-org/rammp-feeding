# snorlax poses

Copies of the robot's pose files (`home.json`, `fork_look.json`, `overlook.json`, `deliver.json`) and `wrist_mount.json`
from `/srv/rammp_feeding/config/` at the end of the 2026-12-03/04 session. The robot's own state dir stays the live
source. Site settings: `config/machines/snorlax.yaml`.

There is no precedent for versioning a robot's state-dir pose files: `tests/poses_flatbot/` holds designed poses that
the sim and the certifier read, so these are kept apart, here, and nothing reads this folder.

- `home.json` (2026-12-04, jogged with the fork held): [20.265, -92.143, 160.629, -121.173, -5.193, -56.189, 62.613] deg.
  The earlier low home drags the hanging fork through the holder, so it is not kept.
- `fork_look.json` (2026-12-04): [0.101, -55.1, 176.6, -97.506, -1.699, -77.502, 86.599] deg.
- `overlook.json`, `deliver.json`: captured 2026-11-13, unchanged.
- `wrist_mount.json`: the wrist camera's mount from the 2026-11-13 calibration, unchanged.
