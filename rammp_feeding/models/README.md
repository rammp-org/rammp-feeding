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

## forkfood.onnx

`food_check.nn`'s classifier. Its training is in `tools/forkfood/`.
