# snorlax site config & poses (December 2026)

Versioned copies of Snorlax's `/srv/rammp_feeding/config/` YAML and JSON files from the **2026-12-11 December 2026 demo** (`rammp-feeding 0.8.79` + `rammp-drinking 0.2.52`). The robot's own `/srv/rammp_feeding/config/` stays the live source; copy these files there when restoring or cloning a Gen 1.5 chair.

## Site YAMLs
- **`local.yaml`** (2026-12-11): Shared site configuration for `rammp-feeding` and `rammp-drinking` — table height (`0.155 m`), bowl/cup obstacles, `poke` defaults (`in_food_n: 20.0`, `slow_mps: 0.08`), `drinking.delivery` (`stop_m: 0.15`, `aim_dz_m: -0.06`), and soda-can grasp tuning (`grip_from_top_frac: 0.2`, `inside_m: [0.0, 0.0, 0.022]`, `squeeze_to: 0.38`).
- **`kit.yaml`** (2026-12-11): Active session-kit overlay layered on top of `local.yaml` (`acquisition.sequence: poke`, `turn_after_tip_clears_m: 0.04`, `utensil.pick` Fjork parameters, `workspace.table_height_m: 0.155`).

## Calibration & Poses
- **`wrist_mount.json`**: ChArUco wrist-camera mount with `tip_px = [338.0, 360.0]`.
- **`overlook.json`** (2026-12-05): `[60.0, 2.587, -179.87, -53.151, -26.87, -106.363, -161.678]` deg.
- **`home.json`** (2026-12-04): `[20.265, -92.143, 160.629, -121.173, -5.193, -56.189, 62.613]` deg.
- **`fork_look.json`** (2026-12-04): `[0.101, -55.1, 176.6, -97.506, -1.699, -77.502, 86.599]` deg.
- **`deliver.json`**: Captured user-facing delivery pose.
- *Additional robot-captured poses* (`meal_look.json`, `drink_scan.json`, `drink_gaze.json`, `drink_hold.json`, `drink_deliver.json`) are captured per-chair via `rammp capture` / `rammp-drink capture`.
