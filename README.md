# rammp-feeding

Robot-assisted feeding on the Kinova Gen3 + Robotiq 2F-85, built as a RAMMP capability engine (`engine_id: feeding`):
it picks up the fork from its holder, locates the bowl and food pieces, pierces and scoops a bite (or lets the user
select a piece on the touchscreen), delivers it to the user's open mouth, and returns the fork to its stand.

- **Latest release (`0.8.79`):** `ghcr.io/rammp-org/rammp-feeding:0.8.79` (GHCR, `arm64`; also `:latest` and `:sha-<commit>`).
- **GPU-accelerated perception (`--runtime nvidia`):** Built on `rammp-cuda:2.4.0-jp6` with TensorRT 10.3 FP16 local detectors for the fork holder and bowl (`~26 MiB` VRAM total), keeping `SAM3` focused on food-piece segmentation.
- **Shared state & platform services:** Runs on `kinova-gen3-ros2 2.3.2` + `RAMMP-CuRobo 2.2.0` (`/rammp_curobo/update_scene` + `/reset`), sharing `/srv/rammp_feeding/{config,runs}` with `rammp-drinking`, with lazy `/scene_camera` subscriptions (zero idle camera load while `/reachability_overlay` has no viewers).
- **`meal_mode` & `reset_meal` (`0.8.79`):** Unified eating and drinking is the top button (`meal_mode`, #1) on both food containers and drinks, paired with non-moving `reset_meal` (#2) to clear stale meal/drink/utensil state cleanly after any stop or interruption. Inside `meal_mode`, the wrist camera locates the bowl, fork holder, and drink from one table overlook (`meal_look`) and hands the drink leg directly to `rammp-drinking` ([interface](docs/interface.md), [UI runbook](docs/ui_runbook.md)).

> See [cheatsheet.md](cheatsheet.md) for the quick operator command reference, [docs/interface.md](docs/interface.md) for the ROS 2 contract, [docs/porting.md](docs/porting.md) for site setup, and [docs/ui_runbook.md](docs/ui_runbook.md) for touchscreen operation.

---

## Architecture

![rammp-feeding System and ROS 2 Architecture](docs/assets/architecture.svg)

---

## How a Meal Goes

![rammp-feeding End-to-End Pipeline](docs/assets/pipeline.svg)

Under the orchestrator, **`meal_mode`** ("Eat and Drink" / "Meal Mode") is the primary touchscreen entry point: it takes one table look (`meal_look`), lets the user alternate **Eat** (which runs **Phase A** fork pick-up → repeated **Phase B** bites → **Phase C** fork put-back) and **Drink** (dispatched directly to `sheppy-drinking` with the measured can pose), and returns `home` on **Done with meal**. Standalone `start_meal` runs Phases A → B → C directly, `finish_feeding` runs Phase C alone (shown on the UI only while holding the fork), and **`reset_meal`** ("Reset meal") resets persisted meal/drink/fork state in place without moving the arm.

---

## Adaptive Overlook Clearance, Bite Acquisition & Recovery (`v0.8.79`)

![rammp-feeding Overlook Clearance and Bite Geometry](docs/assets/bite_geometry.svg)

- **Wrist-measured `table_z` & adaptive overlook:** Whenever the wrist camera measures a taller `bowl_top_z` (e.g., `+11 mm` wrist stereo depth offset), `_vertical_pose` / `vertical_goal` automatically raises the overlook goal along the camera's optical axis so the fork tip stays at least **`+10 mm` above `tip_floor = bowl_top_z + 45 mm`**, while keeping cached overlook yaw stable (`overlook_joints`) and allowing safe upward escape if a start begins slightly under a newly raised floor.
- **Firm-food poke + pry + scoop (`0.8.74`+):** Plunges crisply at **`slow_mps = 0.08 m/s`** with a **`20 N` `in_food_n`** safety ceiling (`persist_floor = false`, `bite_m = 0.0` floor-bound), applies a **`-10°` pry tilt** to seat the piece on the tines, scoops `-90°` level clear of the rim, and checks the tines (`food_check`), automatically retrying with a deeper pierce if empty.
- **Fault & collision recovery (`0.8.77`–`0.8.79`):** `travel_clear()` automatically escapes start-state world collisions against the drink cup, fork stand, or table when moving to `meal_look`, `fork_look`, or `home`; if delivery or retract is interrupted (e.g., head movement causing a plan rejection), the UI offers **`Try bite again` / `Back to bowl` / `Put fork back`** instead of dropping the meal.
- **Fjork holder accuracy:** Uses the local TensorRT FP16 fork-holder detector + `blue_rim` opening/notch alignment (`14.5 mm` Fjork socket eccentricity, true-nadir `back_look` in the arm shape nearest its own for put-back) and `80 mm` holder exclusion when segmenting the bowl.

---

## Getting Started

On a new Jetson, follow the [deployment checklist](docs/porting.md). In short:

1. **Host & manifest:** Ensure `sheppy-feeding` runs with `runtime: nvidia` (enabled in `rammp-deployments/december_2026/sheppy-manifest.yaml`) and `/srv/rammp_feeding/{config,runs}` owned by `1000:1000`.
2. **Site file:** Copy [`config/machines/template.yaml`](config/machines/template.yaml) to `/srv/rammp_feeding/config/local.yaml` and set camera profiles, `utensil.glass_to_tip_m`, `workspace.table_extent_m`, `workspace.bowl_centre_m`, and ChArUco `square_m`.
3. **Calibrate:** `sheppy up` without `feeding`, then run `rammp capture home`, `rammp calibrate-wrist`, `rammp setup`, and `rammp check`.
4. **Feed:** Test `rammp pick-fork` → `rammp feed --bites 1` → `rammp put-fork` by hand; under the orchestrator, start `meal_mode` ("Eat and Drink") from the touchscreen.

When the arm, bowl, or user moves, re-run `rammp setup` (or its individual steps).

---

## Docs

| Page | Contents |
| --- | --- |
| [cheatsheet.md](cheatsheet.md) | **Feeding operator cheatsheet:** emergency stop, 1-command-per-step fork pickup / bite loop / drop-off, ROS 2 actions, and offline twin |
| [docs/flatbot_runbook.md](docs/flatbot_runbook.md) | **Operator runbook:** fine-grained bring-up steps, wrist segmentation checks, and `rammp site` tuning |
| [docs/index.mdx](docs/index.mdx) | Command reference and exit codes |
| [docs/porting.md](docs/porting.md) | Full deployment checklist and recalibration triggers |
| [docs/interface.md](docs/interface.md) | ROS 2 actions, topics, and parameters |
| [docs/session-kit.md](docs/session-kit.md) | `rammp kit` presets, evaluators, and touch-off calculators |
| [docs/ui_runbook.md](docs/ui_runbook.md) | **Feeding from the touchscreen:** bring-up, taps, piece picker, error messages, and stopping |

---

## Repository Layout

```text
rammp_feeding/
  engine.py             CapabilityEngine node (/feeding/execute_action, /feeding/status)
  meal.py               Unified meal_mode state machine (meal_look, Eat/Drink handoff, done_meal)
  cli.py                rammp CLI & staged bring-up commands
  arm.py                Guarded motion execution, cuRobo travel, force/tilt/speed checks
  scene.py              Workspace, adaptive overlook, tip-floor model, cuRobo UpdateScene world
  fork.py               Fork pick-up & put-back state machine (utensil_state.json)
  blue_rim.py           Blue Fjork block & empty-holder notch detector (CAD outline)
  perception.py         Bowl & food-piece segmentation (TRT bowl + SAM3 pieces)
  acquire.py            Over-piece aim, plunge, -10° pry tilt, -90° scoop & food_check retry
  poke.py               Fast single-poke acquisition (slow_mps 0.08, 20 N in_food_n)
  align.py              URDF reachability map & lazy scene-camera alignment overlay
  deliver.py            Swing to user, MediaPipe open-mouth approach, bite wait, retract
  face.py               MediaPipe FaceLandmarker 3D mouth localization
  scene_camera.py       Coarse bowl locate + odom3d alignment & fallback
  wrist_calibration.py  ChArUco wrist-camera mount calibration
  kinematics.py         URDF FK/IK chain & joint-limit margin checks
  ros.py                All ROS 2 clients (arm, cuRobo, SAM3, cameras)
  models/               Local ONNX / TensorRT FP16 fork-holder & bowl detectors
config/
  rammp.yaml            All tuned defaults (motion, force, perception, utensil, delivery)
  camera/ utensil/ bowl/ food/ machines/
docs/
  assets/               Vector SVGs (architecture.svg, pipeline.svg, bite_geometry.svg)
tests/                  Offline unit & bite scenarios (offline.sh), ROS & E2E tests
```

---

## Build and Test

```bash
# Offline unit tests & full fake-robot bite scenarios:
bash tests/offline.sh

# ARM64 CUDA Docker build (Jetson host):
docker build -t rammp_feeding:dev .
docker run --rm --runtime nvidia -v "$PWD:/work" -w /work rammp_feeding:dev bash tests/offline.sh

# ROS wiring & real cuRobo E2E tests (CUDA host):
tests/test_ros.sh
ROBOT=<rammp-deployments>/december_2026/config/robots/gen_1_5 tests/test_e2e.sh
```

To release: bump `<version>` in `package.xml` (and `setup.py`) and merge to `main`. GitHub Actions publishes `ghcr.io/rammp-org/rammp-feeding:<version>` and `:latest`.
