# rammp_feeding: interface

**Rung:** ad-hoc · **Tier:** experimental

## What it does

One node, a capability engine (`rammp-kitchen-capability-engines`' `CapabilityEngine`, engine id `feeding`). It
registers with the orchestrator and moves the arm only in an action the orchestrator starts, at the user's request:
a meal (the fork picked up, one bite each time the user taps Feed a bite, the fork put back), the fork put back, or
`meal_mode` (from 0.8.72): eating and drinking as one action, the drink's part run by the drinking engine at this
action's request. Nothing moves when it starts, and nothing moves between actions.

## Publishes

| Topic | Type | Rate | Meaning |
| --- | --- | --- | --- |
| `/feeding/status` | `std_msgs/String` | 1 Hz and on change | Health: JSON `state` (idle, executing, paused), `action`, `instance_id`, `mode`, `registered`, `mock` |
| `/tf_static` | `tf2_msgs/TFMessage` | latched | `arm_mount -> <scene camera link frame>`, our measured pose, only on a robot whose own `/tf_static` does not place the scene camera |
| `/reset` | `std_msgs/Empty` | once per action | The planner's own world back, as each action ends |
| `/rammp/drive_command` | `rammp_base_interfaces/DriveCommand` | every 0.5 s while asking | `meal_mode`'s base hold only (`meal.stick`): REQUEST_SHARED while its menu or a bite's piece choice selects with the stick, REQUEST_DISABLE as it lets go, REQUEST_ENABLE at Done (the stick centred). Fridge peering's base hold, ported (`rammp_feeding/stick.py`) |

## Subscribes

Only while an action runs (each action's subscriptions are destroyed as it ends); the scene camera only as a meal
finds its bowl (`start_meal`, once a meal), and never with `perception.scene.use` false.

The first `/joint_states` (and the first `/ee_state`) after an action or a `rammp` command makes its node waits up to
`ros.first_sample_s` (10 s) for DDS discovery: 0.4-1.7 s in the twin over 10 fresh processes, once 2.4 s, so a 2 s wait
failed `rammp touch-table` at its first read. A first sample later than 2 s is logged. Every later read waits 2 s, and
a sample is fresh under 0.5 s old. Gripper commands read `/gripper_state`, `/ee_state` and `/joint_states` through the
engine library, which waits its own 10 s (`STATE_WAIT_S`).

| Topic | Type | Required | Meaning |
| --- | --- | --- | --- |
| `/arm/robot_description` | `std_msgs/String` | yes | The arm's model, rooted at `arm_mount` |
| `/joint_states` | `sensor_msgs/JointState` | yes | `arm_joint_1..7`: joints, and torques for the contact stop and the bite |
| `/control_status` | `rammp_common_interfaces/ControlStatus` | yes | The e-stop |
| `/ee_state`, `/gripper_state` | the arm node's | the fork's pick and put-back, the hold checks | The gripper's state, through the engine library |
| `/ee_state` | `rammp_arm_interfaces/msg/EeState` | only with a force switch on (below) | The driver's estimate of the force on the tool, for the force guards, the bite and the hold; stale or NaN: the move that needs it is refused |
| `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | yes | The cameras' frames; on the demo robot, the scene camera's mount |
| `/wrist_camera/color/image_raw`, `.../depth/image_rect_raw`, `.../color/camera_info` | `sensor_msgs/Image`, `CameraInfo` | yes | The wrist camera (topics: the selected camera profile) |
| `/scene_camera/color/image_raw`, `.../depth/image_rect_raw`, `.../color/camera_info` | `sensor_msgs/Image`, `CameraInfo` | `start_meal` | The scene camera |

For the node's life (made once at start, `meal.stick.use`; the stick is only read while the base is SHARED and ours):

| Topic | Type | Required | Meaning |
| --- | --- | --- | --- |
| `/rammp/joystick/xy_twist` | `rammp_peripheral_interfaces/XYTwist` | no | The joystick, best effort: `meal_mode`'s menu and the bite's piece choice |
| `/rammp/mib/status` | `rammp_base_interfaces/MibStatus` | no | The base's state (SHARED, IDLE, ENABLED), best effort |
| `/base/control_status` | `rammp_common_interfaces/ControlStatus` | no | The base's token: still ours |

## Calls

| Name | Type | Served by | Use |
| --- | --- | --- | --- |
| `/execute_joint_trajectory` | `rammp_arm_interfaces/action/ExecuteJointTrajectory` | `arm` | Every move, in position control; cancelled to stop. In joint impedance only with `delivery.approach_impedance` or `delivery.hold.use` |
| `/set_contact_thresholds` | `rammp_arm_interfaces/srv/SetContactThresholds` | `arm` | Only with `delivery.sensitive_contact`: SENSITIVE for the approach, the bite and the hold, DEFAULT after (on an error or a cancel too), with the action's token |
| `/rammp_curobo/plan_to_joints` | `rammp_curobo_interfaces/action/PlanToJoints` | `planner` | Free-space paths |
| `/rammp_curobo/set_world` | `rammp_curobo_interfaces/srv/SetWorld` | `planner` | Our world while an action plans: `planner.world_file`, read by the planner at `planner.world_file_in_planner` (the deployment: the robot's `curobo/task_worlds/feeding_world.yaml`, docs/porting.md section 4). Legacy path with `planner.world_via: file` |
| `/rammp_curobo/update_scene` | `rammp_curobo_interfaces/srv/UpdateScene` (RAMMP-CuRobo 2.1) | `planner` | The same boxes with `planner.world_via: update_scene`, the default: the whole list each push (`replace`), in `arm_mount`, names prefixed `feeding_` but `pedestal`; no file, no mount. The planner's boot world stays beside them; `/reset` clears them |
| `/perception/sam3/detect` | `rammp_perception_interfaces/srv/Detect` | `sam3` | Boxes and masks: the bowl and the food |
| `/setpoint/gripper` | `rammp_arm_interfaces/msg/GripperSetpoint` | `arm` | the fork's pick and put-back only (`start_meal`, `finish_feeding`, `meal_mode`), through the engine library's `self.arm`, with the action's token |
| `/drinking/activate` | `rammp_orchestrator_interfaces/srv/Activate` | `drinking` | `meal_mode` only (`meal.drink.engine`; `""`: never): the chosen drink and the world state with the look's items in it, before each drink |
| `/base/acquire_control`, `/base/release_control` | `rammp_common_interfaces/srv/AcquireControl`, `ReleaseControl` | the MIB's bridge | `meal_mode`'s base hold only (owner `feeding`): the base's token, not the arm's. Never `/acquire_control` or `/estop` |
| `/drinking/execute_action` | `rammp_orchestrator_interfaces/action/ExecuteAction` | `drinking` | `meal_mode` only: the drink (`drink`; `give_sip` and `put_down_drink` where the cup is already held), with this action's token and `params_json` `{"meal": true}`, and for `drink` the look's measure of the chosen drink, `"drink": {xyz, frame, t, height_m, radius_m, label, how, instance_id}` (centre x, y and the top's z in `arm.base_frame`, z `null` for an item placed by its foot; `t` the look's time, epoch s): the drinking engine goes from the look's pose straight to it (its `drinking.meal_direct`) and searches as before where it refuses the measure; cancelled with ours |

## Force switches

The arm driver's force estimate (`/ee_state`: its momentum observer, the force the world applies to the tool, in
`arm_mount`'s axes) and its joint impedance, each behind its own setting in `config/rammp.yaml`. All are off by
default, and with all of them off the engine neither subscribes `/ee_state` nor calls `/set_contact_thresholds`. The
driver models the gripper but not what it holds, so each guarded move zeroes the reading at its start, the arm still.
None has been tried on a robot yet.

| Setting | Default | On |
| --- | --- | --- |
| `delivery.guard_approach` | `false` | The approach stops at `approach_n` (4 N), backs off `approach_retreat_m` (30 mm) along its line, and fails; from 0.8.9 a stop within `early_bite_within_m` (0.15 m) of the mouth is a bite taken early (0.8.9 also took half the way in: removed in 0.8.10); from 0.8.10, with `approach_along_n` (2.0 N) set, the guard judges the force back along the fork's own axis as it turns, and across it at `approach_across_n` (4.0 N), not the magnitude at `approach_n` (retracted, counted, the next Feed picks a new piece), and every stop logs its fraction, distance, turn and per-axis force (event `approach_stop`). From 0.8.16 the question between bites always offers New bite / Same bite again / Done eating (docs/ui_runbook.md) |
| `delivery.guard_back_off` | `false` | The back-off from the mouth stops at `back_off_n` (5 N) and waits for the user to let go (`back_off_wait_s` a try, the panel told each try, for up to `back_off_settle_s` in all, from 0.8.8), then goes on from there, or stops there past that. Its zero, taken with the fork maybe still in the mouth, waits (from 0.8.6): tried again every `force.zero_wait_s` for up to `back_off_settle_s` (300 s), the panel saying "Waiting for the fork to be let go before the arm moves back". From 0.8.53, held with the tip at least `back_off_rebase_m` (0.10 m) back from where it started, it is zeroed again there and goes on with the same guard (at most `back_off_rebase_max`, 2); held `back_off_ask_s` (15 s), the panel asks "Is the fork free of your mouth?" (Fork is free / Stop), and Fork is free goes on from a fresh zero at no more than `approach_mps` |
| `delivery.bite_source` | `joint_torques` | `ee_state`: the bite felt as `bite_ee_n` (2 N) on the driver's estimate |
| `delivery.sensitive_contact` | `false` | The driver's contact thresholds at SENSITIVE for the approach, the bite and the hold (it stops the arm only where the driver enforces contact detection) |
| `delivery.hold.use` | `false` | While the user takes the bite the arm is held in `motion.impedance.soft_hold`, its spring offset to carry the fork; pushed past `max_displacement_m` (40 mm): position control there, then the retract |
| `force.stand.use` | `false` | Into the fork's block and onto its seat: force along the way in near the depth = bottomed out or seated; across it, or high = a miss, stopped and reported |
| `force.plunge.use` | `false` | The plunge stops on force up the fork: `above_food_n` (3 N) above the food, `in_food_n` (10 N) in it; near the planned end that is the floor and the scoop goes on from there |
| `force.stand.datum` | `false` | The fingers go into the fork's block by touch (`force.touch`): aimed `extra_m` (20 mm) past the floor the finder implies, stopped where the force back up changes by `force.touch.along_n` (1 N, against its moving baseline; met higher than halfway down the opening: the block's top, a miss), raised `floor_gap_m` (2 mm, the CAD's floor gap: the tips 36 mm under the block's top, the ridge in its groove) from where the force first rose, then opened. The floor and the hold's height are kept in `utensil_state.json` (`socket_floor`, `held_tool_z`); the put-back seats the block at the hold's height instead of the finder's rim |
| `force.stand.lift_n` | `null` | A number: the lift off the stand stops when the force on the tool changes by more than it (against the moving baseline, `force.touch.baseline_s`): the block dragging the stand |
| `acquisition.plunge.bite_m` | `0.0` | `>0`: the plunge ends exactly this far under the piece's measured top, whatever the floor read beside it (a heap, a layer of pieces), never under the bowl's own floor bound; `food_height_range_m` is then not checked. The piece is then `Food(the bite, 0)` for the break and the scoop |
| `force.plunge.persist_floor` | `false` | With `force.plunge.use`: the bowl floor the plunge meets is kept in `scene_state.json` (`bowl_floor_touched`, until the next `locate-scene`), and later plunges go no deeper than it + `utensil.punch_floor_margin_m` |
| `utensil.pick.rim_z_from_table` | `false` | Both fork finders take the holder's rim height as `workspace.table_height_m` + `utensil.pick.rim_above_table_m` (a ruler), not from the depth or the opening's size; the mask or outline is laid on that height along the camera's rays (where it is across the table, and its turn, as found). Refused without both numbers |

`force.moving.use` (`false`): every guard above and under `delivery` that names no baseline of its own (the stand's,
the plunge's, the approach's and back-off's, drinking's set-down) judges the mean of its last `now_samples` (3) readings
against its mean `baseline_s` ([0.2, 0.5] s) before, and nothing for the first `blank_s` (0.4 s) of the move nor until
that baseline has readings. Off, each zeroes once at its start and judges the level from it, as merged: on Snorlax
(12-03) the stand's guard tripped "3.1 N across, 70 mm above its depth" and "6.1 N across, 121 mm above" in free air
(the estimate's bias changes with pose, 2-5 N between poses, and it lags 25-40 ms; see "The estimate's bias" below).
The robot's presets turn it on
(`rammp kit apply force-moving`: with the stand's `along_n` 1.5 N, `across_n` 3 N). Replayed through that night's
stand traces (`tests/data/snorlax_20261203`, `unit_force.RobotTraces`): no trip where the fixed zero tripped in free air;
free air reached 0.75 N along and 2.2 N across (the fork held, back into the stand); the floor 3.2-6 N along, met
where the fixed zero met it or up to 0.1 s sooner.

The estimate's bias (Snorlax, 12-03/04; the cause not settled): a standalone vertical descent in free air read about
0.1 N per mm of travel; a fit of the `cycle-pick-2` bag finds the bias mostly horizontal (6.3 N before the pick, 8.4 N
after) and changing 0.008-0.017 N per mm between holds; payload missing from the driver's URDF explains about 4 % of
it, per-joint torque offsets fit better (one run: an inference). Either way a guard's zero taken once goes stale over a
long move, and a short-baseline change does not.

Without the datum, the fork's way in at `insert_m` 0.040 bottoms on the socket's floor (Snorlax: 4.3-5.4 N at the
stop, the floor ~41 mm under the found rim): the case `force.stand.datum` replaces.

Calibration still to redo on Snorlax: `wrist_mount.json`'s `tip_px` / `image_region_px` and `local.yaml`'s
`utensil.glass_to_tip_m` (0.285) are the 2026-11-13 values for the old 28.5 cm fork (`site-t18` now sets
`glass_to_tip_m` 0.205; `tip_px` / `image_region_px` are unchanged); redo them with the fjork (`rammp calibrate-wrist`,
a ruler) before a bite runs on the robot.

A guarded stop that does not back off leaves its preload on whatever it met: the next move's joint-torque step guard
sees it let go as a step. On Snorlax the old stand guard bottomed at ~41 mm with 5.3 N, and the lift then tripped the
torque guard (J2 -15.6 to -19.4 N.m). `force.stand.datum` backs off `floor_gap_m` before the fingers open; the old
stand guard (`_into`) does not. Drinking's set-down by touch lowers the fingers off the bar (no torque stop) before they
close; its old `set_down.use` closes the fingers at the stop and the way out runs without the torque guard. The
plunge's floor stop goes straight into the scoop, whose torque guard (`scoop`, 6 N.m) sees the preload let go.

The joint-torque step guard's keys are exactly `guards.torque_step_nm.default` (2.5 N.m), `approach`, `plunge_in_food`,
`scoop`, `free_space` and `fork` (`config/rammp.yaml`); any other key under it is ignored, and the move it was meant
for keeps its own (most straight moves: `default`).

`force.touch` (`rammp_feeding/force.py`) is the primitive these use: a straight move of the tool at `force.touch.mps`
(10 mm/s) that stops when the force back against the way changes by `along_n` (1 N) from its own mean 0.5 to 0.2 s
before (`baseline_s`: a moving baseline; the present the mean of the last `now_samples` 3, the first `blank_s` 0.4 s
not judged, since the estimate's bias changes with the arm's pose (below); one vertical descent read ~0.1 N per mm on
Snorlax in free air; null: from a zero taken at the start), returning where the force first
passed (the datum: the reading's arrival, from the joints at that sample) and where the arm came to rest, then backs off
the way it came. It is refused before moving where the driver's estimate sees a force along the way poorly: its damped
inverse reporting under `min_gain` (0.7) of it, or a newton along it making under `min_lever_m` (0.10) N.m at the joints
(near a singularity). A force across the way, or contact before the caller's minimum travel, stops it as a miss. The
joint-torque step guard stays on during a touch at `torque_limit_nm` (6); `Arm.run` checks it before the force, and a
touch it stops is still a contact (`met: torque`, its onset the force's first reading over the limit if one came, else
where the arm stopped). `rammp touch-table` (no switch: a command)
uses it to find the table under the closed fingertips at `force.table.max_m` (60 mm) at most, recording where for
`rammp kit calc touch-off`. Its side limit is its own, `force.table.across_n` (3 N; Snorlax's observer drifted 1.9-3.3 N
sideways in free air on a slow descent, and the 1 N it used before stopped it 9-10 mm above the table): past it the
touch stops as "a side force, not a contact", logs no "met", and records no height for touch-off. Every number is a
placeholder until the robot's noise in motion and overtravel are measured
(`rammp kit eval touch`). Every move's telemetry now carries its absolute start (`t0`), and a stopped move where the arm
came to rest (`stop_t`, `stop_q`, `stop_tool`, `tool`, `cmd_tool`), for the evaluators' latency and overtravel.

## Motion switches

Two speed-ups of the planned (cuRobo) moves, each behind its own setting in `config/rammp.yaml`. Both are off by
default, and with both off every planned move is planned and timed as before. Neither has been tried on a robot yet.

| Setting | Default | On |
| --- | --- | --- |
| `motion.free_space.retime.use` | `false` | Every planned path keeps its waypoints but is re-timed so each stretch runs as fast as `motion.free_space.dps` (61 deg/s) and `motion.joint_accel_dps2` (45 deg/s^2) allow there, from rest to rest (`arm.optimal_timing`), instead of cuRobo's timing stretched evenly until its single worst point fits. A move carrying the piece or the cup (the swing, the retract's return) runs under `carrying_dps` (45 deg/s) and `carrying_accel_dps2` (30 deg/s^2) instead. A numerical failure times the path as before, logged (`retime_fallback` in the run record) |
| `motion.spline.use` | `false` | Sends C4 quintic B-spline trajectories carrying `(positions, velocities, accelerations)` to `/execute_joint_trajectory` so `kinova-gen3-ros2` runs its quintic Hermite interpolator instead of piecewise-linear interpolation (`rammp_feeding/spline.py`). Replaces `time_scale` on straight/goto moves and replaces bang-bang `optimal_timing` on planned moves with jerk-limited asymmetric S-curves (`decel_ratio: 0.75`, `jerk_dps3: 250`; carrying: `45 deg/s`, `30 deg/s^2`, `decel_ratio: 0.70`, `jerk_dps3: 120`), verified against exact driver quintic-Hermite peaks (`quintic_peaks`). Straight moves keep the waypoints `check_world` checked (only timed and given derivatives). Planned moves are smoothed within `max_dev_deg` (0.25): measured up to 0.27 deg per joint, 2.6 mm at the fork tip and 5.6 mm at the cup; the smoothed path, and the exact-waypoint fallback, get the checks the planned path got (`check_path`, the short way, the joints' summed turn; not the planner's own link check), else the planned path runs as before (`spline_fallback`). A step put before the plan (off a joint limit, `start_escape`) is not smoothed with it. Session-kit presets: `spline`, `spline-cup` |
| `delivery.swing_to_joints.use` | `false` | The swing is planned to the delivery look's captured joints, not its tool pose: no arm shape picked per bite by the planner's IK, and no straight settle onto the pose at `motion.settle_mps`. Only where every limited joint is `margin_deg` (8 deg) clear of its limit (cuRobo refuses a joint goal within 0.1 rad); too near, or no path to the joints that passes the engine's checks: to the pose as before, logged (`swing_goal`). The camera ends where the captured look has it (its pose is the tool's) |

## Orchestrator interface

Served under `/feeding/`, types from `rammp_orchestrator_interfaces`: `activate`, `execute_action`, `control`,
`hibernate`; and `acquire_control`, `release_control` (`rammp_common_interfaces/srv/AcquireControl`,
`ReleaseControl`). It registers through `/rammp_orchestrator/register_engine`. Activated by the perception classes
`food container`, `food` and `fork` (the fork object it creates itself, below), and from 0.8.72 by `drink cup`, `cup`
and `mug` (for `meal_mode` only: on a drink it offers nothing else). Locks the `arm` and the `gripper`.

| Action | Label | Params | Result payload |
| --- | --- | --- | --- |
| `start_meal` | Start the meal | — | `bowl_xy_m`, `fork_instance_id`, `bites`, `bowl_empty` (the bowl ran out), `put_down`; `stopped_after` when the pick stopped part way |
| `finish_feeding` | Put the fork back | — | `put_down`; `already_on_stand` when the fork's state says it is in its holder (nothing moved) |
| `meal_mode` | Meal: eat and drink | — | `rounds`, `bites`, `drinks`, `sips`, `bowl_empty`, `put_down`, `items` (the last look's: role, label, score, xyz, radius, height, how it was placed) |

`start_meal` and `finish_feeding` need a stand to pick the fork from (`utensil.pick.use`). The orchestrator's current build labels each button
with the action id, not the label.

**`start_meal`** is the whole meal as one action: the fork picked up, the bowl found (the scene camera, then the wrist
camera over it), then, on the action's own panel, "Ready for the next bite? Tap Feed a bite or Done eating." Each
Feed a bite is one bite: about 50 s and at most about 105 s (the waits at the mouth are bounded: `node.*` in
`config/rammp.yaml`). The bowl is measured once a meal; every bite uses that reading (its rim, when SAM3 does not find
the bowl in a bite's image). A piece the user did not take stays on the fork, and the next bite presents it again
rather than scooping another. Done eating, or an empty bowl, puts the fork back. A bite that ends `no_bite`,
`presentation_refused` or `no_pickable_piece` (from 0.8.1) does not end the meal: the next question says what happened.
While the question waits, the node sends the orchestrator a progress item every `node.feed_wait_poll_s` (60 s),
under its 120 s silence limit. With no UI to ask (standalone), the meal ends at the first question: the fork picked
up, the bowl found, the fork put back.

**`meal_mode`** (`rammp_feeding/meal.py`, `meal_look.py`, `meal.*` in `config/rammp.yaml`, from 0.8.72) is eating and
drinking as one action, offered on a food container and on a drink (`drink cup`, `cup`, `mug`) alike. Not yet run on
a robot.

1. **The look.** The scene camera sees the bowl, the fork's holder and the drink in a line along the table and loses
   the ones behind, so the meal's items come from the wrist camera instead. The empty gripper, fingers closed, travels
   to the captured pose `meal_look` (`rammp capture meal_look`: high over the table, looking generally at the food's
   container, all three in the image; not captured: `fork_look`, said in the log). There: one colour frame, the
   per-pixel median of `meal.look.depth_frames` depth frames, and one SAM3 call with `meal.look.prompts` (the words
   for the food's container, the fork's holder and a drink). Each detection is measured in `arm_mount` from the depth
   on its mask above the table: its top, the middle of its top's extent, its radius. A mask with too little depth on
   it (a can's sheen) is placed by where its foot meets the table. Detections within `meal.look.merge_m` are one
   object, whose role is the best-scoring word's that its size fits (`meal.look.size_m`); whatever stands where the
   last pick found the holder is the holder. An object further than `meal.look.max_range_m` (0.95 m) from the arm's
   base is dropped: the far side of the table is not this meal's. The event `meal_look` and `meal_look.jpg` are in the run record.
1. **The menu.** The look's picture (`meal_view.py`: each food and drink outlined in sparkling blue, the fork's holder
   outlined plainly, the selected one glowing gold, labels and a title band; 720 x 720 on the overlay feed, drawn in a
   worker process at `meal.view.rate_hz`) with **Eat**, **Have a drink** (one
   button per drink where there are several: "Drink: the left soda can", left to right as in the picture), **Look again**, **Done** and Stop. A tap on a
   drink or the food in the picture selects it (gold) and makes its button the default; a tap on the selected one is its
   button. With the base held (below) the joystick selects too: left / right steps through the food and drinks in
   picture order, held forward (`meal.stick.confirm_hold_s`, 0.8 s) presses the selected one's button, held back
   (`exit_hold_s`, 1.5 s) is Done. The camera turns toward each new selection (`meal.tilt`, `meal_tilt.py`, as fridge
   peering's twitch: 0.3 of the way, at most 4 deg, about the camera's centre, by feeding's IK; refused over 15 deg on
   any joint; latest wins) and is back at the look's exact joints before any leg starts or the look is retaken. The default
   alternates: Eat first, the drink after eating. Nothing tapped for `meal.idle_s` (10 min) ends the meal, the gripper empty.
1. **Eat** is `start_meal`'s own sequence (the fork picked up, the bowl found, the bites one per tap, the fork put
   back), with these differences. The bowl's first look is aimed from the meal's look, with a scene camera of our own
   or without (`perception.scene.use`): its items stand in the world state the eat leg reads, as tracked objects
   would (`meal_food_1`, `meal_fork_1`, `meal_drink_<n>`, in `arm_mount`). The bowl is the look's own measurement
   (`meal.bowl_from_look`): its place and its measured top, which the bowl look trusts before its first move
   (`perception.fork_look_bowl.trust_before_first_move`), so the tip floor over it uses the wrist camera's error.
   **Both the bowl and the holder are measured again from close by before they are touched, from a look aimed at
   the place the meal's look gave them** (`rammp_feeding/aimed_look.py`), never from a pose that only faces where
   they once stood. The bowl (`meal.remeasure`, every eat leg, whatever `skip_wrist_look` says): the place is
   projected into the wrist camera's picture from where the arm is before a frame is taken (its middle outside the
   picture: refused, nothing measured); a bowl found more than `max_off_m` (10 cm) from the look's place is another
   thing and not taken (against a place a look measured; a guessed place, or **Re-scan bowl**, takes the
   nearest bowl however far, as before); one found more than `recentre_m` (3 cm) off, or cut by the picture's edge, has the camera
   re-centred over it and is measured once more, and one still cut is refused. A refusal is the bowl look's
   failure, as "sees no bowl" is.
   The fork's pick goes from `meal_look` straight to a close look over the holder the look saw (`meal.pick_direct`,
   `utensil.pick.near_look`), not up to `fork_look`. The opening is read there with the fork-holder model; an
   opening more than `near_look.max_off_m` (8 cm) from where the look aims is not the holder. No opening from there:
   a wider look from `wider_above_rim_m` (0.45 m) over the same place, and only then the captured `fork_look`, as
   before (also when the close look's pose is out of reach or refused). The pick and
   the put-back go nowhere near `feeding_start` (`meal.direct_moves`): after the put-back the arm goes from over the
   empty holder straight back to `meal_look`, and the last look's items are kept: no SAM 3 again after a leg that
  went well (the chair has not moved, the fork is back, the drink was set down where it stood). The look is taken
  again at **Look again**, after a leg that failed, or once the chair was driven (`meal.look_after_leg: true`: after
  every leg). An eat leg that fails with the gripper empty goes straight back to the menu with one line
   saying what happened (`meal.leg_fail_to_menu`), not `start_meal`'s recovery panel. And, with a drink to give, the
   between-bites question has **Have a drink** beside Done eating, which puts the fork back and goes straight to the
   drink (several drinks: to the menu).
1. **Drink** is the drinking engine's own action on its own node. Feeding ends its panel's goal (the UI holds one),
   closes its arm client (the planner's own world back), calls `/drinking/activate` with the chosen drink and the
   look's world state, and sends `/drinking/execute_action` (`drink`: the pick, the sips, the put-down) with this
   action's token: the arm and the UI check the token, so the drinking engine moves the arm and asks its own questions
   inside feeding's action. Its feedback is relayed as this action's progress (`drink_<phase>`); a cancel of ours
   cancels it and waits up to `meal.drink.cancel_s` for it to stop. Stop on its panel stops the meal. Then the menu
   again, Eat the default.

**The chair stays put.** The point of the meal is that the food, the fork and the drink are all within the arm's reach
from where the chair stands, so nothing in `meal_mode` asks for the chair to be moved once a leg has begun: none of
`start_meal`'s chair line-ups opens inside it (the reach check before the pick, the wrist check at `fork_look`, Back to
align on a failed pick). The food's reach is checked at the look instead (`start_meal`'s own reach map, the event
`meal_reach`): out of reach, the menu has no Eat and says which way to move ("Move closer, about 5 cm, then tap Look
again."), before anything is picked. Found out of reach later, the eat leg ends `bowl_out_of_reach` with the gripper
empty (the fork put back first where it was held) and the menu says to move the food. Where the MIB's ground speed
says the chair was driven since the look anyway (`utensil.pick.base_moved`, the put-back's own check), the next Eat or
drink first looks at the table again: the look's places are in the arm's frame. Only the food's reach is checked at
the look; the fork's pick and the drinking engine refuse an unreachable holder or cup with their own checks.

**The joystick does not drive while it selects** (`rammp_feeding/stick.py`, fridge peering's `base_shared.SharedBase`
ported): the menu takes the base's token (`/base/acquire_control`, owner `feeding`) and repeats DriveCommand
REQUEST_SHARED until `/rammp/mib/status` says SHARED. In SHARED the MIB drives only on the token holder's setpoint (we
send none) and broadcasts the stick on `/rammp/joystick/xy_twist`; the stick is read only while the base is SHARED,
its status fresh and the token still ours, else the menu is taps and the panel only. One hold per meal: taken at the
first menu where the stick may select (not before the meal's first leg with the food out of reach: the user must
drive; found out of reach later before the first leg, driving is handed back), kept across the Eat and drink legs and
the menus after, used by the bite's piece choice while it is ours, taken again at the next menu if it was lost. Let go
once, at the action's end (`stick.end_meal` from `Feeding._execute`'s `finally`): Done waits for a centred stick (at
most `meal.stick.hand_back_wait_s`, 10 s; Stop ends the wait), releases the token and ENABLEs (driving handed back;
not centred in time: left IDLE and the Done notice says to turn driving on at the joystick's screen); a failure or a
cancel releases it and DISABLEs (IDLE), as fridge peering exits. No MIB answering within
`meal.stick.base.enter_timeout_s`: taps and the panel only, logged.

**The bite's piece choice** (`piece_choice.py`, `node.wrist_view.choose_s`, 3 s; 0: none): after perceive, before the
fork moves, the wrist view shows the pieces outlined blue, the engine's choice gold, a countdown at the picture's foot.
A tap on a piece (or the stick left / right, in `meal_mode`) picks another and restarts the countdown; a tap on the
gold one, the stick held forward or **This one** goes at once; nothing: the gold one when the countdown ends. Another
piece is perceive's own candidate for it (no new look); acquire refuses one it cannot reach as it would the first.
Classic acquisition only (`acquisition.sequence: poke` has its own planning and is unchanged).

Started with the fork in the gripper, it goes on with the bites; with the cup in the gripper (drinking's
`drink_state.json`), with `give_sip` then `put_down_drink`. A part that fails with the gripper empty (the fork not
picked, the drink refused or not found) returns to the menu with what happened in its sentence; where the arm moved,
the table is looked at again. A part that fails holding the fork or the cup fails the action as `start_meal` or
drinking would, with the same way out (`finish_feeding`, `put_down_drink`); so does a drink the drinking engine will
not take while the cup is in the gripper (`cup_held`, nothing moved): the fingers never open for the fork on a cup.
A goal the drinking engine has not answered in `meal.drink.accept_s` is cancelled if it is accepted later. With no drinking engine answering, the menu says so and
offers no drink. Mock: the menu once, nothing sent to drinking.

Why the drink is not run in feeding's process: `rammp_drinking` rewrites the shared config when it loads
(`drinking.delivery` over `delivery`, the planner's scene prefix) and keeps module state of its own, which in one
process would change how the fork is delivered to the face. Its node stays in the manifest; `meal_mode` drives it.

**Food on the fork** (`rammp_feeding/food_check.py`, `food_check.*` in `config/rammp.yaml`, **on by default**, from
0.8.12). After an approach stop near the mouth, a refused presentation or no bite felt, with the arm back at
food_detect_start, one wrist frame's box round the tine tips is compared with this meal's frame of the empty fork
(taken at food_detect_start right after the fork pick, where the bowl is found). Food seen: the next Feed presents it
again; none: the bite counts (or a new piece is picked); not known (between the thresholds, no reference, the arm off
the reference's joints): as before, the user asked. Each check: one log line with its score and verdict, the event
`fork_food`, and `fork_food_<n>.jpg` (reference | now | changed pixels) in the run record. From 0.8.13 the score is read
on the tines and within `food_check.mask.ring_px` of them only (`food_check.mask.*`: the tines found in the meal's
reference, `fork_food_mask.png` in the run record), so food moving in the bowl behind the fork no longer counts; still
at food_detect_start only.
From 0.8.14 (`food_check.log_crops`, on) a 160×160 crop round the tine tips is saved about twice a second through
every meal into the run record (`<meal>/fork_crops/<n>.jpg`, at most `food_check.log_crops_max`), each with a line in
`fork_crops.jsonl`: its time, the arm's joints, the engine's step (and deliver's sub-step: swing, present, bite,
retract; `delivered` with the result) and `holding` (the engine's belief: food on the fork from the stab to a felt
bite). These label themselves for a check learned at any pose.

From 0.8.15 a learned check is in the package, **off by default** (`food_check.nn.use: false`). It is a
MobileNetV3-small that reads the same 160×160 crop resized to 128 px, through `cv2.dnn` (the image's OpenCV, no new
runtime; `rammp_feeding/models/forkfood.onnx`, 6 MB, 1.5 ms on one x86 core and 0.8 ms on an M-series core; not yet
timed on a Jetson). It gives `p(food)`: at least
`food_check.nn.food_min` means food, at most `food_check.nn.empty_max` means empty, otherwise not known. It needs
neither the meal's reference nor a fixed pose. At food_detect_start with a reference, the mask check above
cross-checks it: when both are sure and they disagree, the answer is not known; when the net is unsure, the mask's
verdict stands. With no model or no cv2 the reference's check runs as before. Each call saves the crop
(`fork_food_<n>_nn.jpg`) and logs `p(food)`. From 0.8.19 its weights are trained on Blender renders of the fjork's tines
with food, composited over real wrist frames and shippable face plates only (the two smoke-test faces; no FFHQ), plus
the 2026-12-06 meals' logged crops with a seated user, labelled by the person's own answers (`bite_label`,
`bite_choice`) and when the food left (`tools/forkfood/fork_crops_labels.py --truth`). Held out by meal, it read 13 of
14 delivery moments right; one small cheese piece at a tine's side read empty. From 0.8.24 the weights also have
the third seated meal (20261206_224934, the look about 50 cm from the face, three empty stabs carried to it). Held out
by meal (3 folds) at the delivery look: loaded 10 of 12 moments (1 not known, 1 read empty), empty 9 of 9; at the
lift's end, just after the pick-up: loaded 11 of 12 (1 not known), empty stabs 3 of 4 (1 read food). Not yet used
right after the pick-up: too few empty stabs (4) to trust it there. Turn it on only once another held-out seated meal
shows every delivery moment separated. To retrain: `tools/forkfood/fork_crops_labels.py <meal runs> --out labels.json
--test-meals N` labels the logged crops from the engine's steps, then `tools/forkfood/train.py ... --crops-labels
labels.json` and `export_onnx.py`.

**No food, on every carry and at the mouth** (`delivery.no_food.use`, from 0.8.29, **on by default**). From the start of
the swing through the wait at the mouth the delivery keeps one panel open and updates it in place: No food beside
Stop, and Got it / Not now beside them at the mouth, whatever the food check said. With the wiggle unsure, the carry
says "Not sure that came up. Bringing it to you: tap No food if the fork is empty." While that panel is open the Stop
watcher is quieted and one thread reads the UI's events (`engine._BitePress`), so no press falls between the swing's
panel and the mouth's. A No food tap halts the move as Stop does, but the meal goes on: the engine's `check()`, polled
by every move and wait, raises `NoFood` once and the trajectory is cancelled where it is. The arm then backs off if it
is at the user (the retract's back-off, its guards and the person's boxes) and goes back over the bowl. The bite
continues as a mis-pick through `fork_wiggle.Tries`: a different piece, the spot remembered, counted against
`food_check.wiggle.max_tries`, then the question. Each tap is a `bite_choice` event (`at`: carry or mouth) with the
engine's belief and the last food check's verdict and score (`food_check_last`). A No food after a "food" verdict
labels a wiggle false positive.

**Food on the fork after the pick-up, by a wiggle** (`rammp_feeding/fork_wiggle.py`, `food_check.wiggle.*`, from
0.8.26, **off by default**: `food_check.wiggle.use: false`; from 0.8.27 at any pose). Right after the pick-up, before
the swing is planned, the wrist turns `amplitude_deg` (3°) and back about a level axis through the wrist camera's
optical centre, whatever the fork's orientation. With the fork pointing down over the bowl the image moves sideways;
with the camera level, the axis is the one across its view. A pure rotation moves every background point by about
the focal length times the angle, whatever its depth, so the pieces under the tips move as much as the far wall. The
way out is planned and the way back is it reversed, so the turn ends on the joints it started from. The arm's
acceleration cap (45 deg/s²) sets its pace: about 1.2-1.3 s on Snorlax, the food at about 0.03 g. It is refused,
with nothing moved and the verdict unsure, where IK, the joints' margin (`joint_margin_deg`) or the arm's world checks
fail. It runs under the free-space torque-step guard (6 N·m; recorded transits stepped at most 3.5). The wrist
camera's frames are read meanwhile at the camera's own rate. For frames `pair_stride` apart, the background's shift is
read (phase correlation, sub-pixel). Where a pixel looks more like itself unshifted than like the background shifted,
it did not move with the background. An edge lying along the turn's motion looks the same either way and does not
count; a single-axis turn would otherwise read the bowl's such edges as still. Such pixels past the tine tips, beyond
the same map of this meal's empty fork, are on the fork. The empty fork is wiggled the same way at food_detect_start
right after the fork pick, with the fork pointing down over the bowl: about 1.3 s once a meal. The reference must come
from that kind of pose: one taken over another background read the bowl as food (simulated, 27-146 px). With fewer
than `min_pairs` pairs moving at least `gate_px`, the verdict is unsure. The excess count gives the verdict: at most
`empty_max_px` (10) is **empty**, under `small_max_px` (300) is **small**, more is **food**. A pick-up sequence uses
`food_check.wiggle_reference(robot, arm)`, `food_check.wiggle_check(robot, arm, where)` and `fork_wiggle.Tries`. The
bite loop (`Feeding._pick_checked`) acts on it:

| verdict | what the arm does |
|---|---|
| food, unsure | on to the user, as before |
| empty | (`retry`, on) back over the bowl, looks again, stabs a **different** piece, no press; up to `max_tries` (3) stabs a bite; then the question: "Couldn't pick a piece up after 3 tries." (code `pickup_empty`), New bite the default |
| small | (`top_up`, on) one more piece stabbed onto it, once a bite, then on |

From 0.8.45, when the wiggle is unsure at the lift (refused before it moved, or its frames unread) and
`food_check.nn.use` is on, the learned check's verdict on one wrist frame there is used instead: food goes on to the
user, empty stabs another piece as the wiggle's empty does, and unsure goes on as before (event
`food_check_fallback`). On Snorlax (2026-12-07 20:41-20:44) the wiggle was refused at 4 of 6 lifts with a joint
2.9-4.4 deg from its limit (at least 5.0), and the lift's verdict was unsure with the net never asked.

Each empty stab is a `bite_failed` event with stage `wiggle`, and the panel's step says "That one didn't come up.
Trying another piece.". Where a stab came up empty is remembered (`perception.avoid_radius_m`, 20 mm): the ranking
puts pieces there after every other ("tried at hh:mm, skipped" in the pieces-ranked lines) while any other is
pickable, and takes `avoid_penalty` off them after that. A spot is forgotten once a piece comes up near it, after
`avoid_stabs` stabs, or at a new meal. Each call saves `wiggle_<n>_<check|reference>/` in the run record:
`frame_<k>.jpg`, `rigid.png`, `excess.png`, `strip.jpg` (the mean | rigid | the reference's | excess) and
`wiggle.json` (verdict, excess px, px moved per pair, late frames, the turn's timing and joints). It also logs one line
`fork food at <where> (wiggle): ...` and writes the events `fork_wiggle` and `food_check` (after `lift`).

**The poke** (`rammp_feeding/poke.py`, `acquisition.sequence: poke`, `acquisition.poke.*`, from 0.8.28, **classic by
default**). While the meal's question is on the screen and the arm is at food_detect_start, a thread (`poke.Prepared`)
finds the piece (perceive: SAM3, the ranking with the wiggle's failed spots), plans OVER, the poke and the rise as joint
paths, and pre-checks them as one motion (`acquisition.precheck`: the fork's stand, the joints' margins, our tip floor
and boxes). The wrist view is up with the pieces tinted. Every `redetect_s` (2 s) it compares a 64 x 64 grey thumbnail
of the wrist frame with the one it planned on (the largest 8 x 8 block's mean difference, `stale_grey` 6) and looks and
plans again only on a change. Nothing moves. At the press: the plan is taken if the arm's joints are within
`motion.near_pose_deg` of where it was planned, the frame has not changed and it is under `max_age_s`; else it looks and
plans on the spot (event `poke_ready`, `ahead` and why). The yellow ring goes on the chosen piece, then:

| segment | motion | what stops it |
|---|---|---|
| OVER | straight line at `over_speed_mps`, as classic | the arm's world checks before it starts, the default torque-step guard; the force estimate checked fresh before it starts (stale or unsettled: REFUSED, nothing moved) |
| poke, fast | straight down at `fast_mps` (0.12 m/s) after a `ramp_m` start | the force along the fork (`/ee_state`, moving baseline where `force.moving` is on) over `above_food_n` (3 N) while above the piece's top: stopped, the bite fails back over the bowl; a torque step over `guards.torque_step_nm.default` |
| poke, slow | `slow_zone_m` (25 mm) above the floor bound at `slow_mps` (0.03 m/s), a smoothstep between | the force along the fork over `in_food_n` (8 N) once in the piece: the floor met, the poke ends there, kept for the meal (`persist_floor`), the rise from there; a torque step over `plunge_in_food` |
| rise | straight up to the tips `acquisition.scoop.turn_after_tip_clears_m` over the bowl's top at `rise_mps`, turned `tilt_deg` (the break's -3) about the tips over the first `tilt_up_m` and back to straight down by `tilt_back_frac` -- or, from 0.8.48, ending turned toward the scoop's turn where straight down would not do (below) | the scoop's torque-step guard, the arm's world checks (carrying) before it starts |
| wiggle | `food_check.wiggle` with the fork where the rise ended (fork_wiggle's own) | the free-space torque-step guard; refused with nothing moved where its checks fail |
| level | the scoop's continuation from the rise's top (turn to level over the bowl's centre, the lift), pre-checked; from an end tilt, the rest of the turn | the scoop's guards |

From 0.8.48 the rise must end where the next moves can start (`poke.end_tilted_rise`). Every limited joint must be
at least the planner's own joint-limit margin (`planner.joint_limit_margin_rad`, 5.73 deg) +
`acquisition.precheck.end_extra_deg` (0.5) from its limit, because the turn to level, or a way back after Stop, may
be planned from there. With the food check's wiggle on, the wiggle must also plan there. If straight down does not
meet both, the fork ends the rise turned `end_tilt_step_deg` (1) more at a time toward the scoop's turn, at most
`end_tilt_max_deg` (8), and the turn to level then goes on from that tilt (event `poke_end_tilt`). On Snorlax
(2026-12-07 20:41-20:44) J6 ended 2.9-4.4 deg from its limit at 4 of 6 rise ends: the wiggle was refused there, and
after Stop so was the planner. Turning the fork 3 deg toward the turn buys 3-3.5 deg of J6. Neither the elbow (null
space, under 0.5 deg) nor the fork's yaw (J7) changes J6. A poke that cannot end clear within the cap is refused
before anything moves, and another piece is tried.

The floor bound is `workspace.table_height_m + bowl.floor_above_table_m + utensil.punch_floor_margin_m` (or this meal's
touched floor + the margin). No under-tip depth read (`under_read: true` keeps it, logged only), no break, no scoop
rise. The wiggle's verdicts act as in classic (empty: another piece, never leaving the bowl, never level). With the
robot's torque-step guards at 1000 the force along the fork is the poke's only contact stop, which is why a stale
estimate refuses it before OVER. In the 2026-12-06 Snorlax plunges (joint torques through the Jacobian), piercing a
piece changed the axial force by 2-5 N and pressing the floor at 0.008 m/s by 10-20 N: hence 8 N in the food. At 0.03
m/s the observer's 25-40 ms lag and two trip samples let the tines run on about 2.5 mm, about 10 mm at 0.12 m/s.

**The look from a captured pose** (`scene.capture_look`, `workspace.overlook_from_capture`, from 0.8.31, **off by
default**). food_detect_start is the view in `overlook.json`, posed by hand, wherever this meal's bowl is. The file
holds `joints_deg` and also `bowl_xy` and `table_z`: where the bowl's centre and the table's top were when the pose was
taken. The captured tool pose is shifted by the bowl's move (x, y) and the table's (z), so the bowl lands on the same
pixel every meal. It is reached by continuous IK from the captured joints, in the same arm family, with no search
(about 0.03 s offline). With the fork held, the tines may come under our tip floor over the bowl (its top +
`min_tip_above_bowl_m` + the reading's error: 0.269 m on 2026-12-07 for a reading from fork_look, the posed pose's tines
at 0.257). The look is then backed off along the camera's line of sight to the bowl just enough to clear it by 5 mm
(the bowl stays on the same pixel), and the log says by how much. From 0.8.32, where that view does not go (a joint's
margin, the wrist or gripper in the fork's stand), it is turned 15° about the bowl's vertical either way, by IK alone,
with a warning and the event `overlook_fallback`. If the reading's look does not go at all, the arm looks from where
the view was posed (`bowl_xy`), the wrist camera reads the bowl again, and only then does the reach check run (event
`look_reread`). The reach check's search for a chair move stops after `reach.search_s` (3 s). OVER turns the fork straight down by the smallest
rotation from the look, keeping its roll, at the straight-down look's height (`overlook_camera_height_m`). The reach
check and `acquire.precheck` run as before on that one look. `overlook_tilt_deg` is not used while this is on. With it
off, the tilted search (`overlook_tilt_deg` > 0) behaves as before with three changes:
- its result is kept in `state_dir/overlook_search.json` per bowl position and settings, so it survives a restart;
- a bowl read again within 30 mm of the last is reached from the last look by continuous IK, not searched again;
- it runs the chain on 2 arm shapes, not 6.

**The chair lined up with the bowl** (`rammp_feeding/reach.py`, `reach.*` in `config/rammp.yaml`, **on by default**,
from 0.8.4). Between the wrist camera's look at the bowl and the move to food_detect_start, the engine's own chain is
checked at the bowl's measured centre: food_detect_start by continuous IK from the captured overlook, OVER, the plunge
to `utensil.punch_floor_margin_m` over the bowl's floor and the lift back, with `acquisition.precheck`'s joint-margin
rule. Out of reach, it searches the smallest move of the bowl in the base frame that brings it in (rings of
`reach.step_m` to `reach.max_m`), adds `reach.margin_m`, and runs box opening's line-up on the action's panel:
"Move closer, about 5 cm" (its guide's words and rounding), a new look every `reach.look_s`, "Hold still, checking",
then "Ready. Start eating?" with Start; the meal goes on only at Start. Progress phase `line_up` at every look. With no
UI, or after `reach.line_up_s` (300 s), the action fails `not_lined_up` with the last instruction. A check that cannot
run is logged and the meal goes on as before. `reach.use: false` turns it off. `rammp reach [X Y]` prints the same
answer for the bowl as last read (never moves); `rammp detect` refuses at the first look with it.

From 0.8.55 the line-up runs only with nothing in the gripper (2026-12-08, Snorlax: told "Move closer, about 5 cm" with
the fork held, the user moved the chair and the put-back met the stand where the chair had left it):

- **Before the pick** (`reach.before_pick_look`, on by default): with a tapped bowl (`perception.bowl_from_selection`)
  the empty arm looks at it exactly as the meal does after the pick (`rammp detect`: the first look, the wrist camera's
  reading, the chain) and lines the chair up there; the fork is picked only after Start. Only a bowl no chair move
  within `reach.max_m` brings in is refused flat (`bowl_out_of_reach`, nothing moved). When the search for that move
  runs out of `reach.search_s`, the bowl straight nearer the arm is tried on out to `reach.max_m` before saying so.
- **After the pick**, a bowl out of reach (the look, its line-up, or the move over it refused) puts the fork back
  first ("The bowl is too far. Putting the fork back first."), then fails `bowl_out_of_reach` with the move:
  "Move closer, about 5 cm, then start the meal again." No panel says to move the chair while the fork is held.
- **The meal reuses the before-pick look**: once, when it is no older than `perception.fork_look_bowl.max_age_s`
  (300 s, fork_look's own rule) and the chair was not driven since, the meal after the pick takes that wrist-camera
  reading instead of looking again (about 3 s saved); otherwise it locates and looks as before.
- **The put-back** goes to where the pick was in the arm's base frame. The engine follows the MIB's ground speed
  (`ros.mib_status`, `/rammp/mib/status`, `MibStatus.speed`, about 2 Hz, read only) and adds up distance only while it
  stays at least `utensil.pick.base_moved.min_speed_mps` (0.03 m/s) for more than `min_s` (0.5 s: two statuses). Driven
  further than `max_m` (2 cm) since the pick refuses the put-back before it moves (`chair_moved`, recoverable). Not the
  odometry: parked, `/base/odom`'s pose wanders 2 cm and 4 deg and back and its twist reaches 0.06 m/s and 8 deg/s,
  while the MIB's speed reads 0.0000 (Snorlax, 2026-12-08, three samples over 6.5 min). A turn on the spot (no ground
  speed) is not seen; the put-back's torque stop and Release the fork remain for it. That, or the
  put-back's way in stopped with "the block met the stand", ends on a failure panel with **Release the fork** (button
  id `release_fork`, the panel's own: no new action): the fingers close to `utensil.pick.gripper_closed` at
  `utensil.pick.gripper_force`, nothing else moves, and `gripper.holding` and the fork's state are cleared; the person
  puts the fork in its holder by hand. Not known (no MIB status for 3 s, or the pick made by an earlier process): the put-back
  goes as before.

**`finish_feeding`** puts the fork back: the way out after a Stop or a failure that left it in the gripper. From 0.8.6,
with the arm at or near the user (`deliver.at_user`: the utensil level, pointing the delivery look's way, in front of
it or within `delivery.retract.near_look_m` of it) it first goes back the way it came (the bite loop's retract:
straight back to the delivery look, then the planned way to food_detect_start), then puts the fork back; `start_meal`'s
own put-back does the same. From 0.8.48, with the fork's tip over the bowl and under our free-space floor there (a meal
stopped in the poke, the rise, the wiggle or the scoop), it first rises straight up out of the bowl
(`Feeding._out_of_bowl`). From inside the bowl, every way back over the holder, and the way up to fork_look, took the
tip under our floor.

The campaign harness (`tests/campaign/harness.py`, `harness_drink.py`) takes a `stop` in a layout (`{"label": regex,
"nth": n, "frac": f}`): the n-th move whose label matches is stopped that fraction along it, or with `frac` 1.0 just
after it ends (at the mouth, after the approach), as the screen's Stop does. The flow's last action (`finish_feeding`,
`put_down_drink`) then runs from where the arm stopped. `layouts.py --stop` samples such layouts (`--drink` for
pick_up_drink and give_sip).

**The user's boxes** (`user_head`, `user_torso`, round the measured mouth) are in the planner's world from the mouth's
measurement until the retract reaches food_detect_start (from 0.8.6): dropped there, and at the start of any action
unless the arm is still at the user. The put-back, home and the next action never plan with them.

**Guards' zeros** (from 0.8.6): readings that spread more than `force.zero_spread_n` are waited on for up to
`force.zero_wait_s` (3 s) before the move is refused. From 0.8.39 a table-side guard on a moving baseline (`force.moving.use`)
takes its zero at once, whatever the spread (fresh readings still needed): feeding's own pass `settle=False` (the
opening, the seat, the stand, the poke, `force.touch`), and guards built elsewhere opt out by label in
`force.moving.no_settle_labels` (rammp-drinking's "into the handle", "re-seat in the handle", "set the cup down").
Every other guard waits, whoever builds it: the approach, the sip's hold at the mouth, both back-offs, the plunge, and
any guard not known to be table-side. `force.moving.settle_zero` true makes every zero wait. The records of 12-04..07
held 49 waits (median 0.2-0.33 s, longest 1.8 s, none refused); replayed, the moving baseline judges the same with or
without them. The poke checks fresh readings only.

**The fork's floor by torque** (from 0.8.39): the insert into the holder's opening stopped by the joint-torque guard
within `utensil.pick.torque_bottomed_within_m` (0.008 m; `null`: a failed pick, as before) above `insert_m` is the
fingers bottomed out and the pick goes on. 12-05..07: the torque stops at the opening sat 38.8-39.7 mm under the rim
for an `insert_m` of 40 mm and a socket floor at 38 mm. `python3 -m rammp_feeding.guard_replay RUNS --truth
tests/data/guard_truth.json` replays every guard over run folders and counts false trips, misses and margins.

**Off the floor before the fingers open** (from 0.8.43): after the insert bottomed out (by force or by the joint
torques), the arm rises `utensil.pick.bottomed_rise_m` (0.0035 m; 0: none) with the torque guard off before the
fingers open. The stop leaves the arm pressed on the floor, and without the rise the lift's first millimetres let that
go as a 4-5 N.m step on joint 2 that the lift's torque guard read as contact (12-04 06:43, 12-07 20:38 and 20:39: each
lift stopped 4-5 mm up). The lift's recovery counts a torque stop within `seat_tol_m` of the hold as seated, as the
put-back does, and lets go.

**The bowl found but out of reach** (from 0.8.6): the reach check holds food_detect_start's joints to the planner's own
`planner.joint_limit_margin_rad` (0.1 rad), and a refused move over a found bowl fails `bowl_out_of_reach`
(recoverable) with which way to move the chair, not `bowl_not_found`.

**World state.** As the fingers take the fork (the fork's state, `utensil_state.json`, read at each step) the engine
creates an object (a fresh `instance_id` `fork_<hex>`, `perception_class` `fork`) and sets `gripper.holding` to it;
as they let it go, `gripper.holding` is cleared. It is written as it changes, and as a failed action ends, never after
a cancel (the engine library takes none then). With the gripper holding, the orchestrator surfaces the held fork's
actions when nothing is selected. Availability: `start_meal` only with `gripper.holding` empty, whatever
`world_state_checking_bypass` says (box opening's `open_box` is gated the same way); with the bypass off,
`finish_feeding` only with the gripper holding a `fork` object.

**UI.** Every panel is the engine library's `RunUI` (Stop on every one). Done notices are in plain words
(`rammp_feeding/ui_text.py`, from 0.8.1). From 0.8.54 every failure, refusal, Stop and retry question has five lines:

```
I found the bowl but couldn't reach over it.
Source: motion planner (cuRobo)
During: moving over the bowl. The planned move was refused before it started. The fork is still in the gripper.
Details: planner status GOAL_IN_LIMIT_MARGIN; joint 6 would be 1.77 deg from its limit (needs 5.73 deg, planner.joint_limit_margin_rad); at x 0.638 m, y -0.212 m; code bowl_out_of_reach
Tap Put the fork back to return the fork to its holder.
```

The first and last lines are for the user; Source (a fixed list, `ui_text.SOURCES`, set where the error is raised:
`ui_text.tag`, `RobotError.of`, else by its class, code or stage, never by reading the message), During (the step,
whether anything moved, near the user, the fork and the food held) and Details (the key numbers and their limits, the
setting, the planner's status, the code) are for the team. The raw error is whole in the log (`[<action>] failed at
<step> (source: <source>): <code>: <raw>`), the run record (`failure`, `action_result`) and the failed result's
payload (`{"source", "stage", "detail"}`). A refusal before anything moved (`cup_held`, `not_set_up`) shows the same
on a "not started" panel (before 0.8.54 it showed nothing). The messages: [UI runbook](ui_runbook.md).

Error codes: `bowl_not_found`, `perception_failed`, `no_pickable_piece`, `pickup_failed`, `delivery_failed`,
`no_bite`, `presentation_refused`, `move_failed`, `robot_unavailable`, `not_set_up`, `fork_not_found`,
`fork_pickup_failed`, `fork_putdown_failed`, `not_lined_up` (from 0.8.4, recoverable: box opening's code for a
line-up that ended without the user in place), `bowl_out_of_reach` (from 0.8.6, recoverable: the bowl found, the move
over it refused), `no_session_token` (from 0.8.30, recoverable: run orchestrated and the goal carried an all-zero
token, so no panel could be shown; refused before anything moves), `fork_out_of_reach` (from 0.8.36, recoverable: the
fork's holder found too far, said with the chair's move before the way in's search and before anything moves). A cancel stops the move in flight and waits for the arm to settle.

The fork's pick and put-back (both actions; `rammp pick-fork` and `rammp put-fork` by hand). The pick: the
fingers go closed into the opening on the fork's block, open there, lift it, and take it out through the holder's open
side; the empty holder's taped strip is then found, and the seat kept against it. The put-back finds the strip again
(wherever the stand is now; refused when it moved or turned too far), comes back in through the open side, lowers the
block onto its seat and lets go. Both start and end at feeding_start. They are the only actions that command the gripper (`/setpoint/gripper`, through the engine
library, with the action's token).

A lift stopped with the block still in its stand (the drag guard `force.stand.lift_n`, or the joint-torque guard), under
`utensil.pick.lift_recover.max_risen_m` (10 mm) up: with `utensil.pick.lift_recover.use` (**on by default**) the pick goes
back down to where the fingers held the block (guarded, as the put-back's seat), closes the fingers and checks they let
go (the put-back's release), rises out of the opening, records `lift_recovered`, and fails `fork_pickup_failed`
**recoverable**, its message ending "retry pick_up_fork" (the panel: "The fork stuck in its holder, so the arm let go of it ... Try again"; tap Start the meal again). If that recovery stops or the fingers do not read as let go,
the pick fails as before: not recoverable, the fingers in the block, the arm where it stopped. (The engine library's
result carries no suggestions: the retry is in the message.)

Two switches make the fork's moves quicker; both are **off by default and not yet tried on the robot** (with both off
the pick and the put-back are as before). `utensil.pick.quick_way_in: true`: the IK search for the way into the opening
stops at the first arm shape that passes its own checks with every joint `quick_margin_deg` (6) from its limit, its
own seeds in its own order (the arm's joints first), else every seed is tried and it picks as before.
`utensil.pick.retrace_put_back: true`: the pick keeps its planned path home in `utensil_state.json` (`way_home`), and
the put-back's first planned move (to fork_look; a top holder's, back over the holder) runs that path reversed
(`Arm.retrace`, checked with the fork held), where its ends are within `retrace_within_deg` of the move's and no box in
the planner's world new or moved since the pick is within `retrace_clear_m` of the arm along it; else it is planned as
before. The route taken and why is logged and recorded (`fork_way_back`). Settings in `config/utensil/fork.yaml`.

Two switches change how the fork's block and its holder are found; both are **off by default and not yet tried on the
robot** (off: as before). `utensil.pick.finder`: `sam3` (the default: SAM3's mask), `blue` (the block's blue top fitted
to the fjork CAD's outline, `rammp_feeding/blue_rim.py`: numpy and scipy only, tens of ms, no GPU; the height from the
depth, refused by shape, size at that height or a mouth cut by the image's edge) or `blue_sam3` (blue, and SAM3 where
blue refuses). `utensil.pick.back_look.use: true` (a top holder): after the pick the arm looks at the empty holder from
the captured pose `back_look.pose` and keeps the opening in the frame of the holder's blue lip; the put-back looks again
from that pose, finds the lip and goes to where the opening is now, refused (put back by hand) where the lip is not
found or moved or turned past `max_move_m` / `max_turn_deg`. The look pose must see the whole lip (96 x 72 mm) at
least 4 px inside the image from about 250-340 mm, the camera's axis within about 30 deg of vertical, with the held
block's rows at the image's bottom (`back_look.occluded_rows`) clear of it. Each look is recorded (`rim.json`,
`rim_colour.jpg`, `rim_depth.npy`).

Four more, each **off by default and not yet tried on the robot** (off: as before):
- `utensil.pick.held_check.use`: each bite checks the fork is still in the fingers before the plunge (nothing has moved
  toward the food), before the swing, before the approach and after the bite: the gripper's position against where
  the firm hold (`hold_force`) put it after the pick (`utensil_state.json` `held_meal_at`), at most `held_check.tol`
  (0.05; the `fork-held-check` preset: 0.02, two of the robot's 1/114 counts) off and not open within `lock_margin`.
  Not held: the bite stops there (before the approach and after the bite: retracted first), never taken to the face,
  and the bite fails saying so (event `fork_held`; `utensil_state.json` keeps `lost`, and still says holding: a false
  alarm must not have the next pick close the fingers on the fork). No position served, or the fork put in by hand:
  not checked. On Snorlax the hold reads flat to one count for 24 s; the reading with the block gone was never
  recorded there (inferred: the fingers run to the commanded open).
- `utensil.pick.home_rise_m` (0): held and clear of the holder (a side holder: after the slide out), straight up this
  much more at `home_rise_mps` (null: `lift_mps`) before the first planned move (event `home_rise`). Unlike `lift_m` it
  leaves the put-back's way down, from where the lift ended, and the way-in check alone.
- `utensil.pick.then_home` (`true`, as before): `false` ends start_meal's pick where the fork was lifted clear of the
  holder (after `home_rise_m`; a side holder: at fork_look) instead of at feeding_start, and the meal's first move
  (`rammp detect`'s, to food_detect_start) is planned from there, with the checks and world the move home uses (the
  pick's `AtStand`: the fork's tip may start in the stand's column, the planner's world without the stand's block).
  The panel says "Taking the fork over the bowl" for that move; there is no "Going home with the fork". No way home is
  kept (an older one is dropped), so `retrace_put_back`'s put-back plans. The meal's bites then run as the meal's fork
  (`arm.hold(None)` after the bowl is found, both ways). `rammp pick-fork` always goes home (`--stop-after out` ends it
  over the holder). Preset `pick-to-bowl`.
- `utensil.pick.back_look.frames` (1): the put-back's look at the empty holder takes this many looks (each a colour
  frame and its own depth median): the centres' median, the long sides averaged once turned the notch's way; refused
  where fewer than `back_look.min_found` (null: more than half) find it. Each look recorded (`rim.json`, `rim1.json`,
  ...), their combination in `rim_looks.json` with the time taken (event `rim_looks`).
- `motion.free_space.validation_replans` (2 since 0.8.40, was 0): a plan the planner's own post-validation refuses for
  nothing but joints' speeds or accelerations past their limits (`LIBRARY_VALIDATION_FAILED`) is asked for again, at
  most this often (event `replan`), each time a different request: the planner reseeds per request
  (`reseed_each_plan`), so the same request comes back refused the same. A joint goal is nudged by
  `validation_nudge_deg` (0.3) x the attempt (the arm settled onto the exact joints after), a pose goal raised by
  `validation_nudge_m` (0.003) x the attempt. A joint goal within `validation_direct_deg` (3.0) refused so is a straight
  joint line onto it, checked as our own paths are (event `replan`, `then: direct`). Never for a collision, the hold
  (`CONSTRAINT_VIOLATED` has its own, `replans`), a position limit or a discontinuity.
- `motion.free_space.start_escape` (`use` true, `layers` [seat, person], `max_mm` 10, `max_deg` 2, `poses` [home]):
  a start the planner refuses as `INVALID_START_STATE_WORLD_COLLISION` only for boxes of those static chair layers
  ("start collides with seat/armrest (3 mm)"), none deeper than `max_mm`, is planned from the nearest clear pose
  instead: a captured pose in `poses`, or the last planned move's end, at most `max_deg` away. A straight joint step
  onto it is put first, and the step and the plan run as one path, checked and guarded as every path is (event
  `start_escape`). The arm resting 0.3-0.5 deg off home (tracking error) puts it 0-3 mm into the seat's padding at home;
  without this, the first move of an action is refused with no planned way out. Any deeper start, another layer, or
  no clear pose that near: refused as before. With `on_validation` (true) the same goes for a plan the planner's
  post-validation refuses for speed or acceleration on every nudged ask (`validation_replans`) from here: from home
  + 1 deg on every joint, the move to fork_look was refused three times (J2 25.8 > 25 rad/s^2), and from home it
  plans. Rammp-drinking plans through the same `Arm`, so it gets this too.
- `motion.free_space.limit_escape` (`use` true, `extra_deg` 0.5, `max_deg` 5): a start the planner refuses as
  `START_IN_LIMIT_MARGIN` ("arm_joint_6 is 0.098 rad from its position limit [-2.090, 2.090], inside
  joint_limit_margin_rad 0.100") is stepped off the limit first. Every limited joint nearer its limit than the
  planner's margin + `extra_deg` moves straight away from it to there, with nothing else moved. The margin and the
  named joint's limit come from the planner's own message. Then the plan is made from there. The step and the plan
  run as one path, the step sampled every `check_step_deg`, checked (tip floor, the held object against our boxes,
  the tilt) and guarded as every path is (event `limit_escape`). A step past `max_deg` is refused as before. On
  Snorlax (2026-12-07 20:45) a Stop at the poke's rise end left J6 0.098 rad from its limit, and `finish_feeding`
  was refused four times with the fork in the hand. Rammp-drinking gets this too. (0.8.48)
- `utensil.pick.back_via_look` (true): when every plan of the fork's way back over its holder is refused by our tip
  floor, the arm goes up to `fork_look` first (the pick's own look, as the seat's put-back goes) and then plans that
  move once more (event `fork_way_back`, route `via fork_look`). The planner keeps the arm off its boxes but does not
  see the fork (RAMMP-CuRobo has no held-object attach, rammp-org/RAMMP-CuRobo#88): from `food_detect_start` its paths
  took the tip 2-6 mm under our floor on every replan in 11 of 20 runs of one layout, and the fork stayed held.
- A swing refused because its start is in the padded fork stand rises at least the planner's reported depth +
  `acquisition.precheck.planner_margin_m` (`acquire.rise_clear`), and rises again if refused again, up to
  `acquisition.scoop.extra_lift_max_m`. Our own spheres had read 12 mm clear where the planner said 0 mm, so nothing
  rose and the bite failed with food on the fork.
- `reach.before_pick_tolerance_m` (0.0): `start_meal` judges the tapped bowl (`perception.bowl_from_selection`) with
  the reach chain before the fork is picked, and refuses `bowl_out_of_reach` (nothing moved, nothing held, which way
  and how far to move) where the move into reach is longer than this. From 0.8.55 only with
  `reach.before_pick_look: false`; on (the default), the empty arm looks and lines up before the pick instead.
- `utensil.pick.reach`: the holder's way in and up must also keep both of its planned ends (over the opening, the
  lift's end) `planner.joint_limit_margin_rad` + 0.1 deg from every limit, else `fork_out_of_reach` before anything
  moves (a lift ending inside the planner's margin leaves the next move refused `START_IN_LIMIT_MARGIN`, the fork
  held).

**On by default:** `utensil.pick.held_check.put_down` (`true`): the put-back (both actions, and `rammp put-fork`) refuses before
anything moves where the fingers read as not holding the fork, by the same rule (a fork hung on the fingers by hand,
no hold position kept: by the open rule alone). To go on: pick the fork up (`rammp pick-fork`), or with the fork placed
in the fingers by hand, `rammp gripper open` (the CLI; the engine has no action for it). `false`: not checked.

`utensil.pick.grip_notch_side` (null): `+y` / `-y` (the fingers opening along tool x; `+x` / `-x` along y) has the
pick take the fingers' way round in the opening with that tool axis toward the block's notch, where the blue finder
sees it (`opening.json` `notch_side`); the other way round only where that one has no way in (event `grip_way`).
Null, or no notch seen: as before.

`acquisition.precheck` (each bite, `rammp acquire`): before the plunge starts, the plunge, the scoop and the lift are
planned as one motion and checked as they will run, so a refusal comes with nothing in the food: the bite fails before
the plunge with a message naming the part, the joint or link, the limit or box and how far along (event `precheck`;
every clear check logs the nearest joint margin and, with `arm_links`, the nearest the arm came to a box). `use`
(true): the checks the scoop and the lift already got only once the plunge (and the scoop) had moved -- our tip floor,
the utensil against our boxes, joint limits -- run before it; a clear bite moves exactly as before. From 0.8.48 it
also refuses a motion that ends with a limited joint nearer its limit than the planner's joint-limit margin +
`end_extra_deg`: a planned move or the wiggle starts where it ends. Off by default and
not yet tried on the robot: `joint_margin_deg` (0): every limited joint at least this far from its limit over the
whole motion; `arm_links` (false): the arm's links, the 2F-85 and the fork's block (`planner.arm_spheres`) kept out of
our boxes (the fork's stand where the pick left it, the user) on OVER, the plunge, the scoop and the lift -- the
planner checks the arm's links only on its own paths. The links above the wrist are RAMMP-CuRobo's spheres; the
bracelet and the 2F-85 are fitted to the meshes (reading about 8 mm nearer than the meshes at the twin's holder),
Snorlax's bracelet without the vision module, its OAK-D (by its datasheet's size, where `wrist_mount.json` puts it)
and its mount (the deployment's planner spheres). The gripper's spheres are for the fingers at
`planner.arm_spheres_fingers` (0.5..1.0, the fork held near 0.6): fingers served elsewhere are refused, not checked as
if held. `holder_padding_m` (0): the arm kept this much further off the stand than its box, on top of
`utensil.pick.holder_padding_m` (which the utensil's check keeps too, so `site-t18`'s 0 there and this preset's
0.010 add). Preset `scoop-precheck` (`holder_padding_m` 0.010: about 18 mm of real clearance passes).

`utensil.pick.holder_outline_m` (null: `block_m`'s box about the opening, as before): the fork's stand in both worlds
(the planner's and ours: the scoop's check, the pre-check) as the holder's own outline about the opening's centre,
`{notch_side_m, far_side_m, along_m, down_m}`: across toward the block's notch, across the other way, each way along
the long side, down from the rim. Where the blue finder saw the notch (the pick's opening in `utensil_state.json`)
the long side goes toward it; elsewhere (no notch seen, the SAM3 finder, the stand after a put-back) both sides take
the larger. Never smaller than `block_m`'s box. The pick and the put-back leave it out as they leave `block_m`'s (the
stand routine's world has no stand). `utensil.pick.holder_padding_m` (null: `motion.free_space.utensil_padding_m`,
0.01): our checks' margin round the stand's box alone (the planner pads its own); with the outline the wall is in the
box, so `site-t18` sets 0. `site-t18` carries the Fjork holder's.

Each action's result is logged as it goes back to the engine library (`[start_meal] result to the engine library after N
s: returned ... / raised ...`) and recorded (event `action_result`), on success and on failure.

`node.reply_retry` (true) and `node.reply_retry_s` (10.0): the action server's goal and result responses are sent
again until the client's reply reader is matched (`rammp_feeding/reply_retry.py`). Without it, a client that sends
right after it starts (a fresh `ros2 action send_goal`, or a client sending just after the node restarted) can miss its
accept: rclpy (Humble) sends it once, gets the rmw's 100 ms timeout as a warning only, and runs the goal anyway. The
node logs `reply retry installed` at start-up, `reply retry: accept response for goal <id> sent` for each goal, a
warning when a response needed more than one attempt, and an error naming the goal when one never went out (the goal
still runs, its status on `/feeding/execute_action/_action/status`). With an rclpy other than the Humble one it was
written against it logs `reply retry NOT installed` and leaves rclpy as it is.

## Parameters

| Name | Default | Meaning |
| --- | --- | --- |
| `use_orchestrator` | `true` | `false`: standalone (drive it with `ros2 action send_goal /feeding/execute_action ...`) |
| `mock` | `false` | No hardware: every action answers at once, nothing moves |
| `state_dir` | `/config` | The site's state folder (below) |
| `runs_dir` | `/runs` | The run record's folder |
| `record` | `false` | The run record (every stage's images, depth, telemetry, log): a debug setting. `true` turns it on; `false` leaves it to the config layers (`record.enabled`: off by default, on with a kit preset such as `record-on`). To force it off over those: `config: "record.enabled=false"` |
| `camera_profile` | `oak_d_pro` in the fragment | `config/camera/<name>.yaml`: the wrist camera |
| `scene_camera_profile` | `oak_d_pro_w` in the fragment | `config/camera/<name>.yaml`: the scene camera |
| `config` | `""` | Any other setting from `config/rammp.yaml`, as `"a.b=1,c=[1, 2]"` |

## Arbitration

The orchestrator hands its execution token to `/feeding/acquire_control` before it starts an action and takes it
back through `/feeding/release_control` once the action ends. Every arm goal of the action carries that token and the
engine's id (`feeding`) as its sender. On an arm that enforces arbitration, an action started without a token sends no
goals.

## Files (in the container)

| Path | Contents |
| --- | --- |
| `/config/local.yaml` | The site's settings |
| `/config/{home,overlook,deliver,fork_look,meal_look}.json` | Captured poses (and `utensil.pick.back_look.pose`'s, where set); `meal_look`: `meal_mode`'s look, optional |
| `/config/utensil_state.json` | Whether the gripper holds the fork, its seat on the stand, (`retrace_put_back`) the pick's path home, (`back_look`) the opening in the empty holder's lip's frame, where the firm hold put the fingers (`held_meal_at`) and (`held_check`) a fork found gone (`lost`) |
| `/config/wrist_mount.json`, `/config/scene_extrinsic.json` | The calibrations (the scene camera's only where the robot does not place it) |
| `/config/scene_state.json` | This meal's bowl and table |
| `/runs/` | The run record, with `record` on |

Host networking and IPC; run as the owner of `/config` and `/runs`; CPU only.
