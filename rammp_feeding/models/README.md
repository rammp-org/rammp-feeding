# Models

## food_container_brim_seg.onnx

The food container's brim for `bowl.rim_finder: brim_model` (`rammp_feeding/brim.py`; off by default). Classes:
`grabber` (the brim ring) and `lid`. Run through OpenCV's DNN module on the CPU, as `forkfood.onnx` is: the image has
no torch and no ultralytics.

### Provenance

- Source: `capabilities/grab_container/models/food_container_brim_seg.pt` in rammp-kitchen-capability-engines, added by
  PR #117 (merge commit `78a29f38e698ad22b2cdf42783c616c9e8b68c08`). YOLO26n-seg, fine-tuned on that PR's rendered and
  real images of this container (the jar with the blue flange). Its training and its own results are in that PR's
  `models/README.md` and `training/`.
- Source `.pt` SHA-256: `3a6726e48516e789fd0e3cea244d034c95b08806e1ec955202c3dffc07cb71e0`.
- This file's SHA-256: `165b0ee6a335a4d1f5227a1470710ce331f186900af4391c4731909ff453c8ee`
  (`tests/unit_brim.py` checks it).
- Exported 2026-12-07 with ultralytics 8.4.174 (the version grab_container's Dockerfile pins):

  ```
  yolo export model=food_container_brim_seg.pt format=onnx imgsz=416,640 opset=12 simplify=True
  ```

  The input is fixed at 416 x 640: that is what ultralytics' own letterbox makes of the wrist camera's 640 x 400
  frame at the node's `imgsz` 640. Other frame sizes are letterboxed into it. Outputs: `(1, 38, 5460)`, which is
  boxes, 2 class scores and 32 mask coefficients per anchor (no NMS in the graph), and `(1, 32, 104, 160)` mask
  prototypes.

### Agreement with the .pt (offline, Mac)

145 wrist frames from Snorlax, 2026-12-05 to 12-07: every perceive, wrist_look, bowl_look and fork_look frame.
`brim.detect` with this file (opencv-contrib 4.11.0.86) was compared with ultralytics `predict` on the `.pt` (conf 0.5,
`retina_masks`, CPU):

- The same frames found: 136 with a brim and 9 with none.
- Best brim mask: IoU 1.0000 on all 136. At most 1 pixel differs in a frame.
- Confidence: identical to 4 decimals.

A 640 x 640 export (letterboxing to a square) differed: min IoU 0.70, confidence up to 0.19 apart, and one frame found
that the `.pt` misses.

Time per frame (letterbox, net, post-processing) on the Mac's CPU: about 38 ms with OpenCV's threads and 74 ms on one
thread. The `.pt` through torch takes 21-23 ms. Not measured on the robot's Jetson CPU.

### On the real wrist frames (offline, Mac; robot Snorlax, 2026-12-05 to 12-07)

On the 54 perceive frames (food_detect_start, the refine look's pose), with this file and `brim.read`'s fit (the port
of grab_container's `ring_in_frame`):

- 49 of 54 pass the node's gates (rms at most 4 mm, radius 84.3 +- 3 mm).
- Radius: median 82.8 mm (82.3 to 83.1). The outer flange is 82.8 mm by ruler. These are the same numbers, to
  0.05 mm, as the `.pt` through ultralytics and `training/radius.py`.
- The 5 misses: 2 frames saved without the arm's pose (brim found at 0.92 and 0.95, but no fit possible), and 3 frames
  of a meal served in a glass bowl, not the container (20261205_224515, brim at most 0.09).
- On the fork_look frames, the brim was missed in 20261205_224451 (the container cut off at the frame's edge, 0.02)
  and 20261207_032327 (0.44 to 0.48). Those oblique views also fail the rms gate more often (8 of 17 passed on
  12-05).

The wrist_look (refine) frames were saved without depth: the brim was found on 28 of 29 (conf 0.5 or more), but the
fit could not be checked on them.

## fork_holder_seg.pt

The fork holder for `rammp_feeding/fork_holder_model.py` (not used by any finder yet). YOLO11n-seg, three classes in
this order: `opening` (the dark mouth in the Fjork's blue top, at the blue/black edge: what `fork.find_sam3` asks SAM3
for), `fjork_top` (the Fjork's blue top, a ring round the mouth) and `holder` (the whole stand, with the Fjork or
empty). Input 416 x 640, the wrist camera's 640 x 400 frame letterboxed. Ships as the `.pt`: the image runs it through
Ultralytics, as a TensorRT FP16 engine built once per robot into `/config/engines`
(`ros2 run rammp_feeding build_fork_holder_engine`), on torch until then.

### Provenance

- Trained 2026-12-09 from the pretrained `yolo11n-seg.pt` (Ultralytics 8.4.230; the image runs 8.4.174, as the
  kitchen engines' images do), 20 epochs at 640, AdamW, batch 16, no mosaic or flips.
- Data: 6,500 RAMMS (Unreal) renders of the CAD (`fjork_uncut` holder and Fjork, the fork approximated) with every
  surface, the fork's angle and length, the table and room (16 material families: steel, concrete, glass, wood, cloth,
  ...), the lighting and the view randomized, blue bowls and plates as distractors, the gripper's fingertips in view;
  mixed with 107 reviewed real wrist frames from Snorlax (fork looks and bowl views, 2026-12-04 to 12-07, and the
  2026-12-09 lab bag's first half), each repeated 8 times. SAM3 proposed the real masks; each was reviewed by eye.
- Threshold 0.35 (`CONF`), chosen on 19 real frames from 2026-12-08.
- SHA-256: `b937689402954962f1b4f298a120986441ccd7abc9ab72fdb1f7c9ec322a9a30` (`tests/unit_fork_holder_model.py`
  checks it).

### Held out (2026-12-09, never in training or the threshold's choice; offline)

65 frames: 9 fork looks saved by the node, 38 frames from the lab bag's second half, 10 bowl views with an empty
stand and 8 delivery views with no holder.

| | Found | Median mask IoU (worst) | False |
| --- | ---: | ---: | ---: |
| `opening` | 47 / 47 | 0.90 (0.69) | 0 |
| `fjork_top` (the 9 looks) | 9 / 9 | 0.91 (0.79) | 0 on the 8 without a holder |
| `holder` (looks and empty stands) | 17 / 19 | 0.95 (0.38) | 0 on the 8 without a holder |

- Through `find_sam3`'s geometry (the mask laid on the rim's height, the 40 mm width gate), the opening passed on 8 of
  the 9 looks. The ninth is a look with the holder cut off at the frame's top-left corner and the fork across the
  mouth: its mask reads 42.1 mm wide and the gate refuses it. On the same 9 looks a replay of SAM3 with the node's
  prompts passed 8 (and passed a phone on another), and the recorded `blue` finder 6.
- The holder misses are bowl views with only a sliver of the empty stand at the frame's edge.
- Time on 4 CPU cores (x86 desktop, ONNX): 17 ms a frame. Not measured on the Orin, with or without the engine.
- One lab and one table; the arm never acted on it.

## forkfood.onnx

`food_check.nn`'s classifier. Its training is in `tools/forkfood/`.
