# rammp-feeding — Operator Cheatsheet (`v0.8.79`)

> **Rule #1:** Never run the `rammp` CLI while Sheppy's `sheppy-feeding` ROS 2 node is running — only one program may command the arm at a time. Keep another terminal ready with `rammp-stop`.
> **Gen 1.5 / Snorlax (`0.8.79`):** Runs with `--runtime nvidia` (TensorRT FP16 fork-holder + bowl detectors `~26 MiB` VRAM), `meal_mode` + `reset_meal` top-level UI buttons, wrist `table_z` floor + adaptive overlook (`+10 mm` tip margin), `0.08 m/s` / `20 N` firm-food poke + `-10°` pry tilt + delivery recovery prompt, auto start-collision escape, and lazy `/scene_camera` subscriptions.

![rammp-feeding End-to-End Pipeline](docs/assets/pipeline.svg)

---

## 1. Emergency Stop & Read-Only Checks (Never Moves the Arm)

```bash
rammp-stop                     # cancel any move in flight safely (arm holds position)
rammp check                    # verify arm, cuRobo, SAM3, TRT models, cameras, config, poses
rammp state                    # print current joints, tool XYZ, fork tip & tilt, holding state
rammp find-fork                # READ-ONLY: TRT + blue_rim segments fork handle opening & reach
rammp locate-scene             # READ-ONLY: locate bowl & table from scene camera
rammp reach                    # READ-ONLY: verify bowl reachability & chair move hint (if any)
rammp perceive                 # READ-ONLY: SAM3 segments food pieces from overlook
rammp site show                # show current config & captured poses
```

---

## 2. Full Feeding Flow — One Command Per Step

Run each step in order, verify the arm, then run the next.

### Phase A — Fork Pick-Up (Fjork Holder)

| # | Command | What it does |
| --- | --- | --- |
| 1 | `rammp pick-fork --stop-after look` | Close tips & move from `home` to `fork_look` over holder |
| 2 | `rammp find-fork` | **READ-ONLY:** TRT holder + `blue_rim` opening + 3D depth (`14.5 mm` Fjork offset) |
| 3 | `rammp pick-fork --start-at hover --stop-after hover` | Hover over opening — verify alignment before inserting |
| 4 | `rammp pick-fork --start-at in --stop-after in` | Insert straight down into fork pocket |
| 5 | `rammp pick-fork --start-at hold --stop-after hold` | Open grooved tips to lock inside fork pocket |
| 6 | `rammp pick-fork --start-at lift` | Lift fork **straight up** clear of holder & record `utensil_state.json` |

### Phase B — Bite Loop (Repeat While Food Pieces Remain)

![Overlook Clearance and Bite Geometry](docs/assets/bite_geometry.svg)

| # | Command | What it does |
| --- | --- | --- |
| 7 | `rammp detect` | Locate bowl (scene/odom3d + TRT wrist refine) & move to **adaptive `overlook`** (`tip >= tip_floor + 10 mm`) |
| 8 | `rammp perceive` | **READ-ONLY:** `SAM3` food-piece segmentation & 3D target centroid |
| 9 | `rammp acquire --stop-after over` | Align fork tines above target food piece clear of bowl rim |
| 10 | `rammp acquire --start-at over --stop-after hover10` | Optional `10 mm` aim check (tweak with `rammp tip DX DY`) |
| 11 | `rammp acquire --start-at over --stop-after plunge` | Crisp plunge (`0.08 m/s`, `20 N` ceiling) + **`-10°` pry tilt** to seat piece on tines |
| 12 | `rammp acquire --start-at scoop` | `-90°` level scoop lift clear of rim + `food_check` |
| 13 | `rammp deliver --stop-after swing` | Swing to user-facing `deliver` pose |
| 14 | `rammp deliver --start-at look --stop-after look` | Start MediaPipe open-mouth detector & save 3D lip depth (`last_mouth.json`) |
| 15 | `rammp deliver --start-at approach --stop-after approach` | Approach straight to **`8 cm`** short of open mouth |
| 16 | `rammp deliver --start-at bite --stop-after bite` | Wait for bite detection (force/dwell) |
| 17 | `rammp retract` | Retract straight back & return to `overlook` for next bite |

### Phase C — Fork Put-Back & Home

| # | Command | What it does |
| --- | --- | --- |
| 18 | `rammp put-fork --stop-after back` | Move over holder (`back_look` true-nadir `blue_rim` notch align) |
| 19 | `rammp put-fork --start-at lower --stop-after lower` | Lower fork straight down into holder seat |
| 20 | `rammp put-fork --start-at release --stop-after release` | Close tips to unlock from fork grooves (`holding = false`) |
| 21 | `rammp put-fork --start-at up` | Rise straight up clear of pocket & return `home` |

### Shortcuts & Manual Jogging

```bash
rammp pick-fork                 # complete fork pick-up in one command
rammp feed --bites 3            # multi-bite meal (returns home when done)
rammp put-fork                  # complete fork drop-off & return home
rammp home                      # planned return to home (use --direct only if workspace is clear)
rammp gripper open|close        # manual gripper command
rammp up 0.03 | rammp down 0.02 # small guarded straight moves (metres)
rammp touch-table               # force-guarded table height touch-off (closed fingers / bare table)
```

---

## 3. ROS 2 / Sheppy Interface (`feeding_node`)

Launched by **Sheppy** (`rammp-deployments/december_2026/sheppy-manifest.yaml` — `rammp_feeding_docker` pinned to `0.8.79`, `rammp_feeding_latest` on `:latest`, `runtime: nvidia`) or standalone via `ros2 launch rammp_feeding feeding.launch.py use_orchestrator:=false`.

On the touchscreen, both food containers and drinks show **`meal_mode` (#1)** and **`reset_meal` (#2)**; `finish_feeding` appears only while a fork is held.

```bash
# meal_mode (primary UI entry point): one table look (meal_look), Eat <-> Drink loop, Done -> home
ros2 action send_goal /feeding/execute_action \
  rammp_orchestrator_interfaces/action/ExecuteAction \
  "{engine_id: 'feeding', action_id: 'meal_mode', params_json: '{}'}" --feedback

# reset_meal (non-moving recovery): clears stale drink_state.json, last_mouth.json, fork holding flags & gripper state
ros2 action send_goal /feeding/execute_action \
  rammp_orchestrator_interfaces/action/ExecuteAction \
  "{engine_id: 'feeding', action_id: 'reset_meal', params_json: '{}'}" --feedback

# start_meal (standalone feeding): picks up fork, locates bowl, waits for bite taps, puts fork back
ros2 action send_goal /feeding/execute_action \
  rammp_orchestrator_interfaces/action/ExecuteAction \
  "{engine_id: 'feeding', action_id: 'start_meal', params_json: '{}'}" --feedback

# finish_feeding: puts fork back in holder & returns home (after Stop or interrupted meal)
ros2 action send_goal /feeding/execute_action \
  rammp_orchestrator_interfaces/action/ExecuteAction \
  "{engine_id: 'feeding', action_id: 'finish_feeding', params_json: '{}'}" --feedback
```

### Arbitration Token (Required When Sending Manual Goals Under Sheppy)

```bash
# Before ExecuteAction:
ros2 service call /feeding/acquire_control rammp_common_interfaces/srv/AcquireControl \
  "{owner_id: 'feeding', token: [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]}"

# After ExecuteAction finishes:
ros2 service call /feeding/release_control rammp_common_interfaces/srv/ReleaseControl \
  "{token: [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]}"
```

### Status & Diagnostics

```bash
ros2 topic echo /feeding/status            # JSON: state, action, registered, mock
ros2 action list | grep feeding
docker logs --tail 50 sheppy-feeding       # live container logs & TensorRT load check
```

---

## 4. Quick Reconfiguration, Calibration & Pose Capture

```bash
# Inspect feeding config & poses:
rammp site show

# Tune workspace, bowl, fork holder, or delivery stop distance:
rammp site set --table-z 0.155 --bowl 0.56 -0.23 --feed-stop 0.08

# Re-calibrate wrist / scene cameras (ChArUco board):
rammp calibrate-wrist --board              # generate printable PDF in /runs
rammp calibrate-wrist                      # calibrate wrist mount (wrist_mount.json)
rammp calibrate-scene                      # calibrate scene camera extrinsics

# Re-capture feeding poses (saved to /srv/rammp_feeding/config/):
rammp capture home                         # shared home pose
rammp capture fork_look                    # fork-holder hover pose
rammp capture overlook                     # bowl overlook arm-shape reference
rammp capture deliver                      # user-facing delivery pose

# Guided site setup & session kit calculators:
rammp setup                                # interactive step-by-step setup
rammp kit --help                           # presets, touch-off calculators & evaluators
```

---

## 5. Offline MuJoCo Digital Twin

```bash
# Interactive 3D viewer + live wrist-camera HUD:
.venv/bin/mjpython sim/flatbot_live.py --mode feeding --speed 1.0

# Record 1280x720 demo MP4:
.venv/bin/python sim/record_full_demo.py --mode feeding --out out/sim/flatbot_feeding_demo.mp4
```
