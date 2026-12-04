# Session kit

Commands for a robot session: switch settings, judge each test, turn measurements into settings, and run changed code
without publishing an image. None of them moves the arm. Every `rammp kit` command runs through the host's `rammp`
wrapper (porting.md), so it reads and writes the same state folder (`/srv/rammp_feeding/config`) as the node.

## Before the session (once)

- `docker pull ghcr.io/rammp-org/rammp-feeding:latest`, then restart feeding in sheppy. The kit ships in the image.
- Install the development-code helper on the host, from the image:
  `docker run --rm ghcr.io/rammp-org/rammp-feeding:latest cat /module_ws/install/rammp_feeding/share/rammp_feeding/tools/rammp-dev | sudo tee /usr/local/bin/rammp-dev >/dev/null && sudo chmod 755 /usr/local/bin/rammp-dev`
- On the Mac: `cp tools/mac/rammp-kit.conf.example ~/.config/rammp-kit.conf`, then set `ROBOT=` to the robot's
  address. The address lives only in that file.
- `rammp kit apply record-on`. Evaluators read the run record. For the node's own runs, also set its `record`
  parameter to true in the sheppy TUI: the parameter wins over every file.

## Settings: presets

```
rammp kit list                      every preset, one line each
rammp kit show retime               what it sets, and what that changes from now
rammp kit apply retime              shows the diff, keeps a backup, writes state/kit.yaml
rammp kit apply site-t18 --with E=0.53   presets with a {value} ask for it, or take --with
rammp kit apply --set delivery.approach_n=3.5   one value, the same way
rammp kit revert                    undo the last apply; --all undoes every one
rammp kit apply all-new-off         every new switch back to its default (the known-good fallback)
rammp kit status                    what the layer sets, which presets are in force, development code on or off
rammp kit doctor                    typos, wrong types, missing poses, RAMMP_SET shadows,
                                    a wrist_mount.json without tool_from_flange_m or unlike arm.tool_from_flange_m (WARN)
                                    (drinking.* keys are checked only where drinking's defaults are loaded; else a WARN says so)
rammp kit clear                     remove the layer: local.yaml alone again (revertible)
```

`site-t18` also carries two values for the demo's cup and food, measured offline (synthetic wrist views of the CAD
cup and of 20 mm cubes on the 640 x 400 wrist camera), not on the robot:
- `drinking.handle.inlier_m: 0.12` (default 0.03). The demo cup's handle is a C about 203 mm tall with a 66 x 108 mm
  window: the median of its points lands in the window, and at 0.03 only 16 of about 5300 points survive (the find
  needs 80). At 0.12 it was found in 15 of 15 views, its face's normal 0.4-3 deg off; the table enters from about 0.15.
  Drinking reads the same `kit.yaml` (it loads its settings through this package, from the shared state folder):
  `sheppy restart drinking` after the apply.
- `perception.min_box_side_px: 15` (default 25, set for a camera with 3.26x the pixels per mm). At the look height
  0.347 m (fx 398.44) a 20 mm cube is 22.6-25 px, so most were dropped; 15 px is about 13 mm. The aspect limit, the
  in-bowl test and the 20-depth-point minimum still drop slivers.

The kit writes only `kit.yaml`, which sits over `local.yaml`. Your annotated `local.yaml` is never rewritten. A typo
or a wrong type is refused before anything is written. Because the layer sits over `local.yaml`, `rammp site set` of a
key the layer sets has no effect until the layer is undone: `site set` prints a WARNING naming the preset (`rammp kit
revert`, or `clear`). `drinking.*` keys are checked only where drinking's own defaults are loaded (`RAMMP_DEFAULTS`
naming its `config/drinking.yaml`); elsewhere `apply` notes it and `doctor` warns, so spell them carefully. The node reads the layer when it starts, so run
`sheppy restart feeding` after an apply. `rammp` commands read it at their next run. `rammp check` shows a WARN row
whenever a layer is present.

## Snorlax's site values (2026-12-04)

`config/machines/snorlax.yaml` is a copy of the robot's `local.yaml` with the kit layer folded in, as of the night of
2026-12-03/04 (image `b7f1ab1`); the robot's state dir stays the live source. Its poses are in `config/machines/snorlax/`.
`site-t18` carries the geometry, and `pick-speed` the speeds (apply it with `quick-way-in`: together they took the pick
from 45.8 s to about 29 s). With them on the robot: 8 of 8 fork picks, 6 of 6 put-backs.

| setting | value | how it was obtained |
|---|---|---|
| `workspace.table_height_m` | 0.145 | four force touches, gripper closed: `arm_tool_frame` z at contact 0.19333 +- 0.00002 |
| `camera.glass_to_optical_m` | 0.02 | ruler, glass to fingertips 130.2 mm, against depth to fingertips 150.3 mm |
| `utensil.pick.look_offset_m` | [0.0001, -0.0041, 0] | the blue finder's centre against the fingers seen centred; "spot on" by eye on every pick |
| `utensil.pick.opening_m` | [0.024, 0.058, 0.046] | size by ruler; the third value is the depth the engine uses |
| `utensil.pick.insert_m` | 0.04 | the socket floor touched at about 41 mm under the found rim (force, 4.3-5.4 N) |
| `utensil.pick.lift_m` | 0.14 | 0.07 was too low for the new home, 0.22 is not reachable pointing down |
| `workspace.overlook_camera_height_m` | 0.367 | **simulation only, not run on the robot**: with the lower table and the glass offset 0.347 makes `start_meal` refuse on the tip floor rule |

Also measured: the fingertips end 47.9 mm past the URDF tool frame; the holder lip is about 117 mm above the table (CAD 116).

Open: the CAD says the socket is 38.0 mm deep (`blue_rim.SOCKET_DEPTH`), the robot touched its floor at about 41 mm. The
insert check uses `opening_m[2]` when set, else `SOCKET_DEPTH`, so `site-t18` passes only because of the 0.046 there.
`force.stand.across_n: 12` (default 3 false-trips in free air) is interim, until the moving-baseline guard.

## Judging a test: evaluators

```
rammp kit eval                      the latest run, the test picked from its command
rammp kit eval pick-fork            the latest pick-fork run
rammp kit eval force --expect trip --gauge 5.1   force tests take the gauge reading (it is asked if not given)
rammp kit eval find-fork --with find_fork.rim_z_m=0.30   override one criterion for this run
rammp kit eval find-fork --with find_fork.rim_z_m=0.316  holder raised on 20 mm shims (0.306 for 10 mm): the default 0.296 fails it
rammp kit eval find-fork --expect refuse    the finder is meant to refuse (fork block removed, opening turned past max_turn_deg)
rammp kit eval force --expect trip          guard test, contact expected: the stop, rc 8 and the refused presentation are the PASS
rammp kit eval force --expect clear         guard test, no contact: still no stop, no refusal, peak under 0.7 of the limit
rammp kit eval force --rest                 a force trace recorded with the arm still: noise judged as a standard deviation
rammp kit eval overlook --answer pieces=6   the pieces placed in the bowl (asked if not given): the first look keeps them all
rammp kit eval drink                        after rammp-drink find-handle (or pick): the handle's points, tilt, height, opening
```

Without `--expect`, a stop, a refusal or an rc other than 0 is a FAIL, as before.

Each prints PASS or FAIL with the deciding numbers, plus every move's planned time, actual time and joint margin.
Results are kept in the run folder as `kit_eval.json`. The criteria are in `config/kit/criteria.yaml`.

| test | passes when |
|---|---|
| every test | command rc 0, no stop or refusal, each move done and at most 0.3 s over plan, least joint margin at least 10 deg, no re-timing fallback |
| find-fork | opening found (`--expect refuse`: refused instead), rim at z 0.296 ± 0.010 m, within 50 mm of the tape mark; blue: depth and size heights agree within 8 mm; `--compare`: blue and SAM3 within 3 mm and 5 deg |
| pick-fork | J6 at the lift's top -110 deg or higher (less negative; its limit is -119.75, so at least 9.75 deg of margin; designed -103.8); with quick-way-in, find to grasp at most 3 s |
| put-fork | the way back ends within 1 deg of fork_look; seated; back-look: the empty holder's lip above image row 340 |
| retime | every re-timed path within 2 deg of the sent path at a lag of at most 0.25 s; asks whether the food stayed on |
| swing | ends within 1 deg of deliver.json's joints |
| force | zero offset at most 3 N (the mean of the readings before the move: an offset, not noise); at rest (`--rest`, 10 s or more): standard deviation of each axis at most 0.3 N; no contact expected: peak under 0.7 of the limit; contact expected: tripped, with the gauge at most 2 N over the limit (rc 8 and a refused presentation then expected) |
| hold | stiffness 0.03 to 0.7 N/mm, offset at most 8 deg |
| drink | the handle found with at least 1000 depth points (the engine takes 80; 95-124 came with a normal 71-78 deg wrong), its face at most 10 deg off vertical, its centre within 20 mm of the table (`drinking.table.height_m`, else `workspace.table_height_m`) + `drinking.mug.handle_centre_above_bottom_m` (signed error printed: the synthetic views found it 11-15 mm high), an opening found (its size printed); the cup set down within 15 mm of where it stood (needs `drinking.set_down.use`; else the row says "not judged" and why); the run folders are drinking's `drink_pick`, `drink_sip`, `drink_put_down`, `drink_drink`, `drink_find_handle` |
| overlook | pieces kept on the first look equal to `--answer pieces=N` (within `overlook.pieces_off_max`, 0); no piece kept (perceive's "no food in the bowl" or "no piece is pickable") is a FAIL; INFO: how many food detections the size filter (`perception.min_box_side_px`) dropped, and the kept boxes' short side in px |
| bite, poses | the general checks plus that test's own events |

## Measurements into settings: calculators

Each prints the change it proposes and applies it only when you confirm (`--yes` skips the question). Every change
can be undone with `rammp kit revert`.

```
rammp kit calc look-offset --seen 2 -3      fingertips seen 2 mm +x, 3 mm -y of the opening (ruler) -> look_offset_m
rammp kit calc look-offset --moved 2 -3     or what `rammp move` took to centre them
rammp kit calc touch-off                    the latest `rammp state` runs, fingertips touched on the table: at the
                                            mark, at x 750 mm, and once tilted -> table height, mount tilt, and the
                                            tool-frame verdict (0.134 m with puck vs 0.120 m without)
rammp kit calc force-threshold --key delivery.approach_n --gauge 6   the no-contact peaks and the gauge -> the threshold with margin
rammp kit calc carry-caps --slip slid       food slid (or fell) on carrying moves -> lower carrying caps
rammp kit replay                            the blue finder again on the last run's saved frame (no robot)
```

## Changed code without an image publish

From the Mac: `tools/mac/kit-push` copies this checkout to `<state>/dev/` on the robot and restarts feeding.
`tools/mac/kit-push --off` returns to the image.

At the robot, the same steps by hand:

```
rammp-dev on              the image's own code copied to /srv/rammp_feeding/config/dev, to edit in place
rammp-dev on ~/rammp-feeding   or from a checkout on the robot
rammp-dev restart         after an edit (about 1.5 s to the node running it)
rammp-dev status
rammp-dev off             the folder moved to dev.off/, the node restarted on the published image
```

While development code is on, it announces itself on every start, in four places:
- `!!! rammp_feeding: DEVELOPMENT CODE` in the node's log and on every `rammp` command;
- a FAIL "code" row in `rammp check`;
- a `dev` entry in each run's `session.json`;
- `rammp kit status`.

Drinking imports this package, so the overlay reaches it too once restarted: `RAMMP_NODES="feeding drinking"
rammp-dev restart`. Drinking's own code overlays the same way, from `<state>/dev/rammp_drinking/` (copy a
rammp-drinking checkout's `rammp_drinking/` there). `rammp-dev off` moves both aside.

To bypass it for a single command, set `RAMMP_NO_DEV=1`. **Run `rammp-dev off` before the demo.**

## Run folders back to the Mac

```
tools/mac/kit-pull                  the latest run
tools/mac/kit-pull 3                the latest 3      (also: --today, --since 1400, run names, --no-depth)
```

These copy into `~/code-stuff/rammp-demo-evidence/<date>-robot-session/runs/`, with a snapshot of the site's config
files. Nothing on the robot is deleted.
