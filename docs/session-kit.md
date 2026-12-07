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
- `rammp kit apply record-on`. Evaluators read the run record. The node's own runs follow it too: its `record`
  parameter at `false` (the default) leaves the record to the config layers; `true` turns it on whatever they say.

## Settings: presets

```
rammp kit list                      every preset, one line each
rammp kit show retime               what it sets, and what that changes from now
rammp kit apply retime              shows the diff, keeps a backup, writes state/kit.yaml
rammp kit apply site-t18 --with E=0.53   presets with a {value} ask for it, or take --with
rammp kit apply --set delivery.approach_n=3.5   one value, the same way
rammp kit revert                    undo the last apply; --all undoes every one
rammp kit apply all-new-off         every new switch back to its default (the known-good fallback); never a site value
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

### Contact as the datum (force.touch), one at a time

Each preset turns on one item; `rammp kit apply all-new-off` turns them all off again. It writes only the
presets' opt-in switches, never a key the site sets (`site-t18`, `force-stand`, `record-on`, `quick-way-in`,
`pick-speed`, `config/machines/snorlax.yaml`): `force.stand.use`, the finder, `quick_way_in` and `grip_notch_side`
stay as the site has them, so `force-moving` after it still has the stand's guard to run on. Thresholds are placeholders
until the robot's numbers exist: take those first (`touch-table`, below).

| preset | what it turns on | run | judge |
|---|---|---|---|
| `force-moving` | `force.moving.use`, the stand's `along_n` 1.5, `across_n` 3 | any guarded move: the stand's descent first (`rammp pick-fork --start-at hover --stop-after in`) | `rammp kit eval force` |
| `touch-table` | nothing (the record): `rammp touch-table` is a command (its side limit `force.table.across_n`, 3 N: past it "a side force, not a contact", no height recorded) | the closed fingertips about 30 mm over bare table, `rammp touch-table`, 5 times at the mark, once at x 0.75, once tilted (`rammp joint 6 30`) | `rammp kit eval touch` (latency, overtravel, repeatability), then `rammp kit calc touch-off` |
| `stand-datum` | `force.stand.use`, `force.stand.datum` | `rammp pick-fork --start-at hover --stop-after hold`, then `rammp put-fork` | `rammp kit eval touch`, `rammp kit eval put-fork` |
| `lift-drag` | `force.stand.lift_n: 3.0` | `rammp pick-fork --start-at lift --stop-after lift` | `rammp kit eval force --expect clear` |
| `rim-from-table` | `utensil.pick.rim_z_from_table`, `rim_above_table_m: 0.116` | `rammp find-fork` | `rammp kit eval find-fork` |
| `plunge-floor` | `force.plunge.use`, `force.plunge.persist_floor` | `rammp acquire` twice | `rammp kit eval force` |
| `plunge-compliant` | `acquisition.plunge.impedance.use` (the plunge in `motion.impedance.plunge`: about 1.1 N/mm along the fork, 0.25-0.4 across on Snorlax's model; stopped and backed up past `across_n` 3 N or `off_line_m` 6 mm) | `rammp acquire --stop-after plunge` over an empty bowl, at half speed (`--set acquisition.plunge.fast_mps=0.025`, `slow_mps=0.004`), in free air first, then with the piece by the wall | the event `plunge_compliant` (`peak_across_n`, `peak_off_line_m`, `outcome`; `position control` with `why`: not compliant there), `rammp kit eval force` |
| `drink-touch-bar` | `drinking.touch_bar.use` | `rammp-drink pick --stop-after hold` (empty cup first) | `rammp kit eval touch` |
| `drink-set-down-touch` | `drinking.set_down.touch` | `rammp-drink put-down` | `rammp kit eval drink` |
| `drink-handle-z` | `drinking.handle.z_from_table` | `rammp-drink find-handle` | `rammp kit eval drink` |
| `drink-release-check` | `drinking.release_check.use` | `rammp-drink pick`, then `rammp-drink put-down` | `rammp kit eval drink` ("cup let go") |
| `drink-lift-check` | `drinking.lift_check.use` (give `--set drinking.mug.weight_n=N`) | `rammp-drink pick` | `rammp kit eval drink` |

The drinking presets need drinking's image built on this feeding (drinking #11's `FEEDING_REF`).

### The fork's hold, the rise, the holder's looks, the planner asked again

One switch each, all off by default; `all-new-off` turns them off again.

| preset | what it turns on | run | judge |
|---|---|---|---|
| `fork-held-check` | `utensil.pick.held_check.use`, `tol` 0.02 (two counts of the robot's flat hold reading) | `rammp pick-fork`, then `rammp feed` | the events `fork_held` (each reading against `held_meal_at`); a false stop: widen `tol` from them |
| `home-rise` | `utensil.pick.home_rise_m: 0.05` | `rammp pick-fork`, then `rammp put-fork` | `rammp kit eval pick-fork` (the move home not refused or stopped) |
| `pick-to-bowl` | `utensil.pick.then_home: false` (start_meal's pick ends over the holder, and goes from there straight to food_detect_start; `rammp pick-fork` still goes home) | start_meal from the touchscreen (Start the meal), one bite, Done eating | the meal's `move` events: after the pick, "to look at the bowl" with no "to feeding_start" before it; the put-back goes through |
| `rim-looks` | `utensil.pick.back_look.frames: 3` (a top holder with `back_look.use`) | `rammp pick-fork`, then `rammp put-fork` | `rammp kit eval put-fork`; `rim_looks.json` (the spread, the time) |
| `plan-again` | `motion.free_space.validation_replans: 2` | any planned move | the events `replan` |
| `scoop-precheck` | `acquisition.precheck.arm_links`, `holder_padding_m: 0.010`, `joint_margin_deg: 2.0` | `rammp pick-fork`, then `rammp feed` | the events `precheck` (`clear`: the nearest the arm came to the holder; `refused`: the link, the box, how far along) |
| `stab` | `acquisition.break.use` (`turn_deg -3`, `pivot tip`, `back`); the scoop straight up until the tips are 50 mm over the bowl (`turn_after_tip_clears_m 0.05`), rolled 180 deg there about the fork's own axis (`roll_deg 180`, joint 7: the level fork curved side up), then the turn to level over the bowl's centre: `turn_deg -90`, `rot_exp 1`, `waypoints 80`, `end_over bowl_centre`, `lift_m 0.12`; the delivery look rolled with it (joint 7 of `rammp capture deliver`'s joints + 180: capture the look with the roll off); `plan_level` (a turn the arm cannot follow is planned); `acquisition.plunge.bite_m 0.014` (14 mm under the piece's top, whatever the floor read beside it: one cube of a heap or a layer), `utensil.punch_floor_margin_m 0.004`; scoop-precheck's `arm_links`, `holder_padding_m 0.010`, `joint_margin_deg 2`. From the proposed overlook `[59.702, 2.689, 154.039, -48.173, -15.888, -103.064, 26.769]` the arm follows the turn (offline); from the saved one the turn is planned (cuRobo's path untried) | `rammp acquire` (food stuck to the bowl), then `rammp deliver --start-at swing --stop-after look` (the face seen from the rolled look), then `rammp feed` | the events `break` (planned and reached angles), `scoop_roll` (which way, joint 7's travel), `scoop_route` (continuation or planned, and why), `precheck`; the piece off the floor before the lift and the fork upright until it is clear of the bowl, by eye. `all-new-off` turns off the fixed bite, the break, the straight start, the roll, `plan_level` and `arm_links`; the scoop's turn and `rot_exp` are the site's: `rammp kit revert` |

`utensil.pick.grip_notch_side` has no preset: which side should face the notch is the site's choice (`--set
utensil.pick.grip_notch_side=+y`).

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
| `utensil.pick.holder_outline_m` | notch side 0.0511, far side 0.0282, along 0.052, down 0.117 | **computed, not touched on the robot**: the twin's CAD colliders (walls and lead-ins, the top 40 mm) about the opening; down: the lip about 117 mm over the table (below) |
| `utensil.pick.holder_padding_m` | 0.0 | **the twin's arithmetic, not measured**: the outline is the holder's wall, so no padding stands in for it |
| `utensil.pick.grip_notch_side` | -y | the way round of the 2026-12-04 cycle picks (wrist images matched to CAD renders); the tip calibration holds for this way only |
| `utensil.pick.lift_m` | 0.14 | 0.07 was too low for the new home, 0.22 is not reachable pointing down |
| `workspace.overlook_camera_height_m` | 0.367 | **simulation only, not run on the robot**: with the lower table and the glass offset 0.347 makes `start_meal` refuse on the tip floor rule |

Also measured: the fingertips end 47.9 mm past the URDF tool frame; the holder lip is about 117 mm above the table (CAD 116).

Open: the CAD says the socket is 38.0 mm deep (`blue_rim.SOCKET_DEPTH`), the robot touched its floor at about 41 mm. The
insert check uses `opening_m[2]` when set, else `SOCKET_DEPTH`, so `site-t18` passes only because of the 0.046 there.
`force.stand.across_n: 12` (default 3 false-trips in free air) is interim, until the moving-baseline guard (`rammp kit apply force-moving`: along 1.5 N, across 3 N on the
sliding reference; the kit layer sits over `local.yaml`, so its `across_n` replaces the 12).

## Snorlax's session values (2026-12-07)

The kit layer (`/srv/rammp_feeding/config/kit.yaml`) at the end of the 2026-12-06/07 session, as it ran with image
0.8.35. These values changed during that session. Most have had one robot session, so the code defaults stay as they
are: these are the site's choices, not defaults.

| setting | value on Snorlax | code default | note |
|---|---|---|---|
| `acquisition.sequence` | `poke` | `classic` | the poke (0.8.28), with the stab's 3 deg break in the rise; one session |
| `food_check.wiggle.use` | true | false | food on the fork judged right after the pick-up, by the wrist wiggle; one session |
| `food_check.nn.use` | true | false | the learned food check (`models/forkfood.onnx`); one session |
| `food_check.use` | true | true | |
| `utensil.pick.gripper_closed` | 0.9 | 0.9 (since 0.8.35) | at 1.0 the foam pads load the fingers, and a finger broke in testing |
| `utensil.pick.gripper_speed`, `hold_force` | 0.5, 0.3 | 0.2, 0.5 | |
| `acquisition.precheck.holder_padding_m` | 0.0 | 0.0 | the kit's 0.01 removed |
| `perception.food_inside_bowl_min`, `food_max_frac_of_bowl` | (removed: 0.8, 0.15) | 0.8, 0.15 | the kit's -1.0 / 100.0 overrides from earlier tests taken out |
| `workspace.overlook_from_capture`, `overlook_tilt_deg` | false, 0 | false, 0.0 | the tilted and captured looks tried and turned off again |

Layout, from the same session: with the fork's stand at about (0.59, 0.01) and the bowl at about (0.48, -0.18) in
`arm_mount`, the fork pick is quick and the bowl is in reach. Placed elsewhere, the fork pick took about 20 s and the bowl
was out of reach. At the end of the session, `utensil_state.json` had the stand at (0.584, 0.016), and
`scene_state.json` had the bowl at (0.546, -0.161) after the wrist camera's refinement.

Drinking's values and findings from the same night are in rammp-drinking's `docs/snorlax-site.md`.

## Judging a test: evaluators

```
rammp kit eval                      the latest run, the test picked from its command
rammp kit eval pick-fork            the latest pick-fork run
rammp kit eval force --expect trip --gauge 5.1   force tests take the gauge reading (it is asked if not given)
rammp kit eval find-fork --with find_fork.rim_z_m=0.30   override one criterion for this run (a fixed rim height)
rammp kit eval find-fork --with find_fork.rim_above_table_m=0.136  holder raised on 20 mm shims (0.126 for 10 mm)
rammp kit eval find-fork --expect refuse    the finder is meant to refuse (fork block removed, opening turned past max_turn_deg)
rammp kit eval force --expect trip          guard test, contact expected: the stop, rc 8 and the refused presentation are the PASS
rammp kit eval force --expect clear         guard test, no contact: still no stop, no refusal, peak under 0.7 of the limit
rammp kit eval force --rest                 a force trace recorded with the arm still: noise judged as a standard deviation
rammp kit eval overlook --answer pieces=6   the pieces placed in the bowl (asked if not given): the first look keeps them all
rammp kit eval drink                        after rammp-drink find-handle (or pick): the handle's points, tilt, height, opening
rammp kit eval touch                        a run with touches (rammp touch-table, the fork's floor, the cup's bar and set-down)
```

Without `--expect`, a stop, a refusal or an rc other than 0 is a FAIL, as before.
A guarded move whose end is contact is the exception: the put-back's way onto the seat and the way in bottoming
within their tolerance (`fork.py`'s `_into` records `stop_meant`). Its move row passes, and the stop is judged by its
peak back along the way, at most `force.end_contact_max_n` (6.0 N), with or without `--expect`. On Snorlax (12-04) the
one guarded seat stop read 5.4 N at 10 mm/s against a 3 N limit; the way in's floor read 4.3-5.4 N; the twin 2.9-3.6 N.

Each prints PASS or FAIL with the deciding numbers, plus every move's planned time, actual time and joint margin.
Results are kept in the run folder as `kit_eval.json`. The criteria are in `config/kit/criteria.yaml`.

| test | passes when |
|---|---|
| every test | command rc 0, no stop or refusal, each move done and at most 0.3 s over plan, least joint margin at least 10 deg, no re-timing fallback |
| find-fork | opening found (`--expect refuse`: refused instead), rim at the run's `workspace.table_height_m` + 0.116 (the holder's lip by CAD) ± 0.010 m (`find_fork.rim_z_m`: a fixed height instead), within 50 mm of the tape mark; blue: depth and size heights agree within 8 mm; `--compare`: blue and SAM3 within 3 mm and 5 deg |
| pick-fork | J6 at the lift's top -110 deg or higher (less negative; its limit is -119.75, so at least 9.75 deg of margin; designed -103.8); with quick-way-in, find to grasp at most 3 s |
| put-fork | the way back ends within 1 deg of fork_look; seated; back-look: the empty holder's lip above image row 340 |
| retime | every re-timed path within 2 deg of the sent path at a lag of at most 0.25 s; asks whether the food stayed on |
| swing | ends within 1 deg of deliver.json's joints |
| force | zero offset printed, flagged past 3 N, not judged (the mean of the readings before the move: the estimate's standing bias, 0.9-5.7 N on Snorlax's stand moves with nothing touching); at rest (`--rest`, 10 s or more): standard deviation of each axis at most 0.3 N; no contact expected: peak under 0.7 of the limit; contact expected: tripped, with the gauge at most 2 N over the limit (rc 8 and a refused presentation then expected) |
| touch | a pass-through (a touch whose `min_travel_m` is past its end, as `force.stand.datum`'s fast leg "into the opening": recorded `expect: nothing`) met nothing, and any contact on it FAILS as early; each other touch met along its way, past its `min_travel_m` (where: the tip's z where the force first rose, how far along, how far on, how soon at rest); from the onset to the arm at rest at most 150 ms, and at a touch's speed (10 mm/s or less) at most 1.5 mm on past the onset; `rammp touch-table` runs: the latest 3-5 touches' heights within 1.5 mm of each other. The same latency and overtravel rows appear in `force` for any guard's stop. Placeholders until robot numbers exist |
| hold | stiffness 0.03 to 0.7 N/mm, offset at most 8 deg |
| drink | the handle found with at least 1000 depth points (the engine takes 80; 95-124 came with a normal 71-78 deg wrong), its face at most 10 deg off vertical, its centre within 20 mm of the table (`drinking.table.height_m`, else `workspace.table_height_m`) + `drinking.mug.handle_centre_above_bottom_m` (signed error printed: the synthetic views found it 11-15 mm high), an opening found (its size printed); the cup set down within 15 mm of where it stood (needs `drinking.set_down.use`; else the row says "not judged" and why; with `drinking.set_down.touch` the landing is judged against the hang the bar's touch measured, the log's "landed N mm above where it would"); with `drinking.release_check`, the cup off the fingers after the put-down (the force in front of the handle within 1 N of the empty fingers' there before the pick; else "not judged"); the cup's walk (INFO) between each two finds of the handle that follow each other, in this run or from the previous drinking run's last; the run folders are drinking's `drink_pick`, `drink_sip`, `drink_put_down`, `drink_drink`, `drink_find_handle` |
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
rammp kit calc cup-walk                     the handle found before a pick and after its put-down (rammp-drink find-handle,
                                            the cup untouched between) -> drinking.set_down.yaw_back_deg and offset_m
                                            moved against the walk; another cycle and again measures what is left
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
