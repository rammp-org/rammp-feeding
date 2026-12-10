# Feeding from the touchscreen

How to run a meal from the UI on Snorlax: bring it up, what to tap, what each message means, and how to stop. It
follows box opening's runbook (rammp-kitchen-capability-engines `docs/DEMO_TESTING.md`, "With the UI"). The
[deployment checklist](porting.md) sets up the robot. The [interface reference](interface.md) has the actions, the
world state and every setting.

**Tested so far:** offline unit tests, the mock engine, and (2026-12-05, by the deployments team) the real orchestrator
and UI bridge with feeding `:latest` in Docker, with no arm. **Not yet run from the touchscreen on the robot.**

## Before you bring it up

1. The robot is set up per the [checklist](porting.md) sections 5 to 7: the site file, the captured poses and the
   calibrations are in `/srv/rammp_feeding/config`. `rammp check` passes. Run it with the `feeding` node stopped,
   because the `rammp` command and the node must not run at once.
2. rammp-deployments is on a commit with #228. `config/robots/current` is gen_1_5
   (`uv run scripts/set_robot.py december_2026/config/robots/gen_1_5`), and
   `config/robots/gen_1_5/curobo/task_worlds` is writable by uid 1000 (#228's write check). Without it, every planned
   move fails: "The planner couldn't load the feeding area's obstacles."
3. The fork is in its holder, the bowl is on the table beside it, and the user is seated facing the delivery look.
   With no scene camera, each Start measures the bowl from the fork pick's look at `fork_look`
   (`perception.fork_look_bowl`), so the bowl must be in that view; the log says "the bowl from fork_look: ..." and
   then either "the bowl as the wrist camera saw it from fork_look at this meal's start" or "FALLBACK, the bowl where
   it is laid (workspace.bowl_centre_m; ...why...)". `rammp find-fork` at `fork_look` shows the same reading without
   moving. Ahead of both (`perception.bowl_from_selection`, on): the food container the user tapped, as the stack's
   tracker placed it, when it was seen within 3 s of Start and passes the same sanity limits; the log says "the bowl
   from the tapped food container (...)" or "...: none -- why", and after the wrist camera's look "N mm from the first
   look's (source selection)".
4. The arm is not e-stopped and has no faults.

## Bring it up

```bash
cd ~/rammp-deployments
sheppy up gen_1_5_full --manifest december_2026/sheppy-manifest.yaml
```

`gen_1_5_full` selects `rammp_feeding_latest` (`ghcr.io/rammp-org/rammp-feeding:latest`, pulled at every start), the
orchestrator, the UI bridge, the Unreal UI, and box opening. Feeding is up once its log says `feeding up` and
`reply retry installed` (`docker logs sheppy-feeding`). It registers with the orchestrator as engine `feeding`.

**Try it without the arm first.** Select `feeding_mock` for the `feeding` node in the profile: the same panels, a
fake meal, and nothing moves. The panels say "Mock: ... No arm motion.", and the mock's question between bites waits only 5 s.

## What to tap

Tap the food container on the screen (perception class `food container`). Its panel shows one button per available
action. The orchestrator's current build labels buttons with the action id, not the label feeding registers:

| Button (id) | Registered label | What it does |
| --- | --- | --- |
| `start_meal` | Start the meal | The whole meal: picks up the fork (about 30 s), finds the bowl, then asks between bites. Offered only when the gripper holds nothing. |
| `finish_feeding` | Put the fork back | Hangs the fork back in its holder. This is the way out after a Stop or a failure that left the fork in the gripper. With the fork already in its holder, nothing moves. From near the user it first moves back over the bowl the way it came; the failure panel says so ("The fork is still in the gripper, near you. Put the fork back: the arm moves back over the bowl, then returns the fork to its holder."). |
| `open_box` | Open the container | Box opening's. Hidden while the gripper holds the fork. |
| `meal_mode` | Meal: eat and drink | Eating and drinking in one go (below). Also the one button feeding adds to a drink's panel (`drink cup`, `cup`, `mug`), beside drinking's own. |

During `start_meal` the panel shows the step ("Picking up the fork", "Finding the bowl", "Picking up the food",
"Waiting for an open mouth", ...) with **Stop**. Between bites it asks:

> Ready for the next bite? Tap Feed a bite or Done eating.

- **Feed a bite**: one bite. Picking a piece, the swing, the wait for an open mouth (at most 25 s), the bite (at most
  25 s) and the way back take about 50 s, and at most about 105 s.
- **Done eating**: the fork goes back in its holder and the arm goes home. The final message says how many bites were
  taken, for example "The meal is finished (3 bites). The fork is back in its holder." Tap **Done**. It closes by itself
  after 60 s.

From the second question on (0.8.16), the same three buttons are always there, in the same places: **New bite** (pick
up a new piece, then bring it), **Same bite again** (bring the fork back as it is, no stab), **Done eating**. What the
engine believes only changes the sentence above them ("Bite taken. Ready for the next one?", "No bite was felt. The
food may still be on the fork.", ...) and which one is marked the default (`"default": true` on the button).

At the mouth, while the arm waits for the bite: "Take the bite when you're ready. Tap Got it if you took it, or Not
now." with **Got it** (the bite counted, back over the bowl: for a bite the force did not feel), **Not now** (back over
the bowl with the food, no bite) and **Stop**. A felt bite still needs no press.

A bite that fails with the arm still near the bowl (0.8.17) -- the pick-up refused before it moved or stopped by a
guard, or the swing to you refused by the planner -- does not end the meal: the arm goes back over the bowl and the
question comes back with "Couldn't pick that piece up." or "Couldn't find a way to bring it to you from there." and
the same three buttons. The same failure three times in a row adds "That has failed 3 times: the bowl or fork
holder may need moving." Only where the arm cannot get back over the bowl does the meal end as before.

**Labelling mode** (`delivery.label.use`, off by default; for data meals): after each delivery, one or two quick
panels ask what really happened and whether food is on the fork (10 s each, `delivery.label.timeout_s`; no press:
"unlabelled", the meal goes on). Each answer is the event `bite_label` in the run record.
- An empty bowl ends the meal the same way: "The bowl is empty. The meal is finished (...)".

The question stays up for as long as nobody answers. Feeding sends the orchestrator a progress update every 60 s
(`node.feed_wait_poll_s`) while it waits, so the orchestrator's 120 s silence limit never cancels a meal. Every step of
a bite also sends one.

## Meal mode (eat and drink)

Not yet run on the robot. Once per site: `rammp capture meal_look` with the wrist camera high over the table, the
bowl, the fork's holder and the drink all in its image (without it the look is the fork pick's, and a drink is found
only where it stands in that view).

Tap the food container or the drink, then `meal_mode`. The arm rises to its look (a few seconds) and the panel shows
what the wrist camera found: the food and each drink outlined in sparkling blue, the fork's holder outlined plainly,
the selected one glowing gold. Choose by tapping the picture (a tap selects, a tap on the gold one goes), by the panel's
buttons, or by the joystick once the panel says "Joystick: ...": left or right to step, hold forward to go, hold back
for Done. While the joystick selects, the chair does not drive. The camera turns slightly toward each selection.
The buttons:

- **Eat**: the meal as `start_meal` runs it. Between bites, **Have a drink** puts the fork back and fetches the drink.
- **Have a drink** (several drinks: one button each, or tap one in the picture): the drinking engine's panels take
  over (the pick, "Ready for a sip?", the put-down) and its **Stop** stops the meal. Then the menu is back. A drinking
  image that does not yet read the goal's `"meal": true` shows its own Done notice first: tap **Done** (or wait up
  to 60 s for it to close).
- **Look again**: after something on the table was moved.
- The chair is positioned before the meal, with the food, the fork and the drink all within the arm's reach, and
  stays there. With the food out of reach the menu has no **Eat** and says which way to move; nothing asks for the
  chair to be moved once eating has begun.
- **Done**: ends the meal. The gripper is empty at the menu, so nothing is left to put back. "Let go of the joystick
  to drive." means driving comes back once the stick is centred.
- From the first menu where the joystick selects until the meal ends, the chair does not drive (through Eat, the
  drinks and the menus between). **Done** hands driving back once the stick is let go (within 10 s; Stop ends the
  wait). If it was not, or the meal failed or was stopped, turn driving back on at the joystick's screen.
- With the food out of reach before the first leg, the joystick still drives (the menu is taps only) so the user can
  move closer.

The sentence says what was found ("I can see the food, the fork and a drink."). "I can't see a drink." or "No drink
for now: the drinking engine is not running." means the drink button is missing for that reason. A part that ends
early with nothing in the gripper comes back to this menu with why.

## When the chair is too far from the bowl

The chair can stop anywhere, and the arm rides on it. Once the wrist camera has looked at the bowl (before the arm goes
over it), feeding checks that its own moves reach the bowl from where the chair stands: over the bowl, straight down to
the bowl's floor and back up. If they do not, the arm stays where it is and the panel tells the user how to move the
chair, as box opening's line-up does (from 0.8.4):

| The panel says | Meaning |
| --- | --- |
| Move closer, about 5 cm (or back, left, right; "a little" under 4 cm) | Drive the chair that way. Distances are rounded to 5 cm. Left and right are the user's, facing the table. |
| The arm cannot see the bowl. Move the chair in front of it | The wrist camera lost the bowl while the chair moved. |
| The arm cannot reach the bowl from here | No chair move within 30 cm helps. Check the bowl and the chair. |
| Hold still, checking | The bowl is in reach. The camera looks once more. |
| Ready. Start eating? (**Start**, **Stop**) | In place. **Start** goes on with the meal; the arm moves only after this tap. |

The camera looks again about every second while the user moves (`reach.look_s`). Stop works as on every panel. After
5 minutes without Start (`reach.line_up_s`) the meal ends with "The bowl is out of the arm's reach from where the
chair is." and the last instruction, error code `not_lined_up`. To check from a terminal: `rammp reach` (the bowl as
last read; never moves).

From 0.8.55 this happens **before the fork is picked**, with nothing in the gripper: the arm looks at the bowl first,
the user lines up, and the fork is picked after Start. The screen never asks for a chair move while the fork is held.
If the bowl turns out to be out of reach after the pick, the arm says "The bowl is too far. Putting the fork back
first.", puts it back, and only then says how to move ("Move closer, about 5 cm, then start the meal again").

**Never drive the chair while the fork is in the gripper.** The put-back goes to where the fork was picked. If the
chair has moved since (the base's own ground speed, a real drive of more than 2 cm), the put-back is refused before it moves; if it meets the holder off its
place, it stops. Either way the panel shows **Release the fork**: hold the fork, tap it, and the fingers let go
(nothing else moves); put the fork in its holder by hand.

If the UI bridge rejects the line-up's panel twice (the screen cannot show it), the meal ends at once with the
failure `bowl_out_of_reach` (recoverable) and its instruction instead of waiting with nothing on the screen (0.8.18).
From 0.8.18 the engine also no longer loses its panel when the bridge refuses the first update of a just-accepted goal
(the 2026-12-06 meal, where "Move closer, about 5 cm" never showed): that update is sent again to the same goal.

## What the fork is going for (the wrist view)

From 0.8.21, while a bite is found and picked up, the screen opens the wrist camera's view. It uses the bridge's engine
overlay feed, the same feed place_container shows its picker on. It is drawn in RAMMS's look:
- the pieces SAM3 found outlined in blue, the one the fork goes for in gold;
- once the camera moves, a gold ring on the landing point;
- no words in the picture but the piece choice's countdown;
- 800 x 500, framed on the bowl.

**At the question between bites** (`acquisition.sequence: poke`, Snorlax's): the wrist view shows the pieces outlined
in blue and the one the next bite goes for in gold. Tap another piece to make it the next (the panel says "Piece i of n
outlined in gold"; one the arm cannot reach is refused and the old one stays), tap the gold one to feed. In meal mode
the joystick works too: left or right steps through the pieces, hold forward to feed, hold back for Done eating (hints
at the picture's foot). The buttons work as before.

**Choosing another piece** (`node.wrist_view.choose_s`, 3 s; 0 turns it off): before the fork moves, a bar counts down
at the picture's foot. Tap another piece to go for it (the countdown restarts), tap the gold one or **This one** to go
at once, or wait. In meal mode the joystick works too: left or right steps, hold forward to go; the chair does not
drive meanwhile and stays still after.

The words are on the panel, as the step text:
- **Looking for the food**: the live view.
- **Going for this piece**: the pieces outlined, the chosen one gold (and the choice's countdown).
- **Over the piece**, then **Picking it up**: the ring stays on the landing point as the arm moves, framed round it.

The feed closes before the arm swings to the user. Switches (`node.wrist_view`): `use: false` turns the view off and
puts back "Finding the food" and "Picking up the food". `crop: false` shows the whole frame.

To check it in one meal:
- The feeding engine logs `wrist view: shown on the screen` and `set_overlay_visible(True) accepted by
  ui_bridge_node` at each bite's "Finding the food". It logs `wrist view: hidden (N frames sent)` before the swing.
- The bridge logs `engine overlay show requested by 'feeding' -- calling UE Remote Control function
  'OpenCameraFeed'` and `engine overlay shown by 'feeding'`. Its `camera_stream_node` logs `overlay frame #1:
  channel=2 stream_id='engine/overlay' ... 800x500 fmt='rgb8'`. It logs `engine overlay hide requested by 'feeding'`
  at the swing.

A failed frame is logged once (`wrist view: ... failed`). The view stops and the meal goes on.

## When a bite does not go as planned

These keep the meal going. The next question says what happened, and **Feed a bite** tries again (with the same food,
if it is still on the fork):

| The question starts with | Meaning |
| --- | --- |
| No open mouth was seen, so the arm went back. The food is still on the fork. | No open mouth within 25 s. |
| No bite was felt. The food is still on the fork. | The mouth opened, but no bite was felt within 25 s. |
| The arm couldn't bring the food close enough to your mouth. The food is still on the fork. | The approach to the mouth was refused. |
| There is food in the bowl, but no piece the fork can pick up. | Nothing pickable. Nudge the food toward the middle, or tap Done eating. |

## Failure messages

Any other failure ends the action with a red message and **Done**. The message says what happened, where things are,
and what to do. The raw error is not shown on the panel. It is in the node's log as
`[start_meal] failed at <step>: <code>: <raw message>`, and in the run record (event `action_result`).

| Message starts with | Error code | What to do |
| --- | --- | --- |
| Feeding isn't set up on this robot yet | `not_set_up` | A calibration, capture or setting is missing: `rammp check`. |
| Part of the robot's software didn't respond | `robot_unavailable` | Check the arm driver, the planner and the cameras are up. |
| The planner couldn't load the feeding area's obstacles | `robot_unavailable` | The planner cannot read feeding's world file: step 2 above. With `planner.world_via: update_scene`: the planner refused our boxes (its log says why: a dim of 0, a name its world already has) or runs a RAMMP-CuRobo before 2.1.0 (no `update_scene`). |
| The bowl wasn't found | `bowl_not_found` | Bowl on the table, in the scene camera's view. Try again. |
| The bowl is out of the arm's reach from where the chair is | `not_lined_up`, `bowl_out_of_reach` | The fork is back in its holder: move the chair as the message says and start the meal again (above). |
| The bowl was found, but the arm can't get over it from where the chair is | `bowl_out_of_reach` | Fork held: tap Put the fork back first, then start the meal again (the line-up comes before the pick). |
| The chair has moved since the fork was picked up | `chair_moved` | Hold the fork, tap **Release the fork**, put it in its holder by hand. |
| The fork met its holder away from where it was picked up | `move_failed`, `fork_putdown_failed` | The same: **Release the fork**. |
| The camera couldn't make out the food | `perception_failed` | Try again. Check SAM3 is up if it repeats. |
| The fork couldn't pick up a piece of food | `pickup_failed` | Check where the arm is. |
| The arm couldn't bring the food to you | `delivery_failed` | Check where the arm is. |
| The fork's holder wasn't found | `fork_not_found` | Fork in its holder, in view. Try again. |
| The fork's holder is too far for the arm from where the chair is | `fork_out_of_reach` | Nothing moved. Move the chair as the message says (or the holder nearer the arm), and start the meal again. |
| The fork stuck in its holder, so the arm let go of it | `fork_pickup_failed` | The fork is back in its holder. Try again. |
| The fork couldn't be picked up / put back in its holder | `fork_pickup_failed` / `fork_putdown_failed` | Check where the arm and the fork are. Put the fork back by hand if needed. |
| The emergency stop is pressed, The planner couldn't find a safe path, ... | `move_failed` | The arm driver's and the planner's own failures, in the words every capability uses (`capability_ui.wording`). |

When the fork is still in the gripper, every failure and every Stop ends with:

> The fork is still in the gripper. When the arm is clear, tap Put the fork back.

The orchestrator then shows the fork's own buttons when nothing is selected. Feeding writes `gripper.holding` (a
`fork` object it creates) as the fingers take the fork, and clears it as they let go. `start_meal` and box opening's
`open_box` stay hidden until `finish_feeding` has put the fork back.

## How to stop

| How | Effect |
| --- | --- |
| **Stop** on the panel (first choice) | Cancels the action. The arm stops where it is and holds. The message says "Stopped. The arm is holding still where it was." plus where the fork and the food are. |
| The software e-stop (box opening's runbook, "How to stop the robot") | The arm holds where it is, powered. Motion is refused until it is released and the faults are cleared. |
| Stopping the `feeding` node (sheppy, or Ctrl-C on a standalone node) | Cancels the action in flight: the move stops, the arm settles, the node exits. |
| Physical e-stop | Last resort: it cuts power. |

After a Stop with the fork in the gripper, check the arm is clear of the user and the bowl before tapping
`finish_feeding`. If it is not, move it clear first (teleop, or the arm control panel).

## Logs and records

- The node's log: `docker logs sheppy-feeding`. Each action's result is logged as `[<action>] result to the engine
  library after N s: returned ... / raised ...`. A bite that keeps the meal going is logged as
  `the bite ended <code>: <raw> -- the meal goes on`, and world-state writes as `world state: the gripper holds ...`.
- The run record (`/srv/rammp_feeding/runs`, only with the node's `record` parameter on): every stage's images,
  depth and telemetry. Events include `action_result`, `bite_failed` and `step`.

## Known gaps

- Not yet run from the touchscreen on the robot.
- `meal_mode`: not yet run on a robot or in the twin. The drinking engine prefers a tracked cup within 10 cm of the
  look's reading over the look's; it writes `gripper.holding` with the look's id (`meal_drink_<n>`); a can has no
  perception class, so it starts a meal only from the food's panel (the look still finds it).
- The buttons show action ids (`start_meal`, `finish_feeding`), not the labels feeding registers. The fix is in the
  orchestrator (`_build_selected_panel` uses `av.action_id`).
- The orchestrator's `world_state_checking_bypass` is on by default. `finish_feeding` is then offered even when the
  fork is in its holder (it moves nothing then). `start_meal`'s empty-gripper gate does not depend on the bypass.
- A Stop during the pick's lift or slide out, after the fingers took the fork, leaves `gripper.holding` unwritten (the
  engine library takes no write after a cancel). `finish_feeding` is still offered, and the next action writes it.
- The engines re-register about every 35 s, and the orchestrator can lose an action's token in that window (the
  node's log: `standalone/no session token: skipping update_user_panel`): the panel then stops updating. The
  deployments team is investigating.
