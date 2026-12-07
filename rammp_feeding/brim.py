"""The food container's brim from the wrist camera, by grab_container's brim model (bowl.rim_finder: brim_model; off by
default: engine, the SAM3 mask and its rim fit, scene_camera.bowl_at). numpy and OpenCV's DNN module only: no torch.

The model is rammp-kitchen-capability-engines' food_container_brim_seg.pt (#117: a YOLO segmentation model, classes
grabber -- the brim ring the gripper pinches -- and lid), exported to ONNX (models/food_container_brim_seg.onnx,
models/README.md). grab_container's node runs it through ultralytics at conf 0.5 and fits a circle to the brim's mask
(grasp.ring_in_frame); this is that, without ultralytics:

  detect   the colour frame letterboxed to the net's fixed input, 416 x 640 (input_hw_px: what ultralytics' own
           letterbox makes of the wrist camera's 640 x 400 at the node's imgsz 640; grey 114 pads), its two outputs --
           boxes, class scores and 32 mask coefficients per anchor; 32 mask prototypes -- kept over conf, per-class
           NMS (iou 0.7), each mask the prototypes' sum cropped to the letterbox, resized to the frame, > 0 inside its
           box (ultralytics' retina_masks)
  ring     the best grabber mask -> the brim: its height the median of its depth points in the base frame (the brim is
           flat), its outer edge the mask's convex hull (the mask's ring is often broken; its contour then runs round
           the inner edge too) met with that height along each pixel's ray, a least-squares circle through it. Refused
           when the hull's rms off the circle is over rms_max_m or its radius is not radius_m within radius_tol_m (a
           partial or wrong mask), as the node refuses
  table    the depth points in an annulus round the circle (table_annulus_m out from its radius, under the brim) through
           scene_camera.table_height, the engine's own table fit; too few: refused

read() never raises for a reason of its own: dict(ok=False, why=...) and the caller falls back to the engine's fit.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

NAMES = ("grabber", "lid")                  # the model's classes, in its order
DEFAULTS = dict(model="models/food_container_brim_seg.onnx", input_hw_px=[416, 640], conf=0.5, iou=0.7,
                radius_m=0.0843, radius_tol_m=0.003, rms_max_m=0.004, min_depth_px=30, depth_range_m=[0.2, 2.0],
                table_annulus_m=[0.010, 0.060], min_table_px=50)     # (config/bowl/front.yaml brim_model: the same)

_net: dict = {}


def settings() -> dict:
    """bowl.brim_model's keys, DEFAULTS where unset."""
    from rammp_feeding.config import cfg
    got = cfg.get("bowl.brim_model", None) or {}
    return {k: (got.get(k) if got.get(k) is not None else v) for k, v in DEFAULTS.items()}


def model_path(p) -> Path:
    p = Path(str(p))
    return p if p.is_absolute() else Path(__file__).resolve().parent / p


def net(path):
    """The ONNX net through cv2.dnn, loaded once per path."""
    p = model_path(path)
    if _net.get("path") != p:
        import cv2
        _net.update(net=cv2.dnn.readNetFromONNX(str(p)), path=p)
    return _net["net"]


# ------------------------------------------------------------------ the network and its post-processing
def letterbox(rgb: np.ndarray, hw=(416, 640)) -> tuple[np.ndarray, float, tuple[int, int]]:
    """The frame scaled to fit hw (height, width) and padded round it with grey 114, centred (ultralytics' LetterBox):
    (the padded image, the scale, (left, top) padding in pixels)."""
    import cv2
    H, W = (int(v) for v in hw)
    h, w = rgb.shape[:2]
    r = min(H / h, W / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (W - nw) / 2, (H - nh) / 2
    im = rgb if (nw, nh) == (w, h) else cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
    im = cv2.copyMakeBorder(im, top, H - nh - top, left, W - nw - left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return im, r, (left, top)


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    """Greedy non-maximum suppression on xyxy boxes: the kept indices, best first."""
    order, keep = list(np.argsort(-scores)), []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order:
        i = order.pop(0)
        keep.append(int(i))
        if not order:
            break
        rest = np.array(order)
        xx1, yy1 = np.maximum(boxes[i, 0], boxes[rest, 0]), np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2, yy2 = np.minimum(boxes[i, 2], boxes[rest, 2]), np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        o = inter / np.maximum(area[i] + area[rest] - inter, 1e-9)
        order = [int(j) for j, v in zip(rest, o) if v <= iou]
    return keep


def postprocess(out0: np.ndarray, out1: np.ndarray, shape: tuple[int, int], scale: float, pad: tuple[int, int],
                conf: float, iou: float, hw=(416, 640)) -> list[dict]:
    """The net's raw outputs -> detections, best first: dict(name, conf, box (xyxy, frame pixels), mask (the frame's
    size, bool)). out0: (1, 4 + classes + 32, anchors) -- cx, cy, w, h in the letterboxed input's pixels, the class
    scores (sigmoid already), the mask coefficients; out1: (1, 32, mh, mw) the mask prototypes."""
    import cv2
    p = np.asarray(out0)[0].T                                  # anchors x (4 + nc + 32)
    protos = np.asarray(out1)[0]
    nm, mh, mw = protos.shape
    nc = p.shape[1] - 4 - nm
    cls_scores = p[:, 4:4 + nc]
    cls, sc = cls_scores.argmax(1), cls_scores.max(1)
    keep = sc >= conf
    p, cls, sc = p[keep], cls[keep], sc[keep]
    if not len(p):
        return []
    xyxy = np.column_stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2])
    picked = []
    for c in np.unique(cls):                                   # per class (ultralytics: not class-agnostic)
        idx = np.nonzero(cls == c)[0]
        picked += [int(idx[i]) for i in nms(xyxy[idx], sc[idx], iou)]
    picked.sort(key=lambda i: -sc[i])
    H, W = shape
    left, top = pad
    g = mw / float(hw[1])                                      # the prototypes' pixels per input pixel
    ct, cl = int(round(top * g - 0.1)), int(round(left * g - 0.1))
    cb, cr = ct + int(round(H * scale * g)), cl + int(round(W * scale * g))
    out = []
    for i in picked:
        b = (xyxy[i] - [left, top, left, top]) / scale
        b = np.clip(b, 0, [W, H, W, H])
        with np.errstate(all="ignore"):                        # (numpy 2's matmul warns falsely on some BLAS)
            logit = (p[i, 4 + nc:] @ protos.reshape(nm, -1)).reshape(mh, mw)[ct:cb, cl:cr]
        m = cv2.resize(logit.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) > 0.0
        cols, rows = np.arange(W), np.arange(H)                # inside its box (ultralytics' crop_mask)
        inbox = ((rows >= b[1]) & (rows < b[3]))[:, None] & ((cols >= b[0]) & (cols < b[2]))[None, :]
        out.append(dict(name=NAMES[int(cls[i])] if int(cls[i]) < len(NAMES) else str(int(cls[i])),
                        conf=float(sc[i]), box=[float(v) for v in b], mask=m & inbox))
    return out


def detect(rgb: np.ndarray, path=None, conf: float = 0.5, iou: float = 0.7, hw=(416, 640)) -> list[dict]:
    """The brim model (the ONNX file at path; None: bowl.brim_model's) on one RGB frame: postprocess's detections."""
    import cv2
    n = net(path if path is not None else settings()["model"])
    im, r, pad = letterbox(np.ascontiguousarray(np.asarray(rgb)[..., :3]), hw)
    n.setInput(cv2.dnn.blobFromImage(im, 1 / 255.0, swapRB=False))       # (RGB already: the net's own order)
    out0, out1 = n.forward(n.getUnconnectedOutLayersNames())
    return postprocess(out0, out1, rgb.shape[:2], r, pad, conf, iou, hw)


# ------------------------------------------------------------------ the ring
def fit_circle(xy: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Least-squares circle through 2D points: (centre, radius, rms distance from it) -- grab_container's fit_circle."""
    A = np.column_stack([2 * xy, np.ones(len(xy))])
    (a, b, k), *_ = np.linalg.lstsq(A, (xy ** 2).sum(axis=1), rcond=None)
    r = float(np.sqrt(max(k + a * a + b * b, 0.0)))
    return np.array([a, b]), r, float(np.sqrt(np.mean((np.linalg.norm(xy - [a, b], axis=1) - r) ** 2)))


def ring(mask: np.ndarray, P: np.ndarray, uv: np.ndarray, zc: np.ndarray, cam, o: np.ndarray, Rc: np.ndarray,
         s: dict, keep: np.ndarray | None = None) -> dict:
    """The brim from its mask (the colour image's size): P the depth points in the base frame, uv their colour pixels,
    zc their depth from the camera, keep those that may be brim (None: all); cam the camera's model (its colour rays),
    (o, Rc) the colour camera in the base frame. -> dict(centre_xy, radius_m, brim_z, rms_m, depth_px) or
    dict(why=...)."""
    import cv2
    from rammp_feeding.perception import _in
    lo, hi = (float(v) for v in s["depth_range_m"])
    on = _in(mask, uv) & (zc > lo) & (zc < hi)
    if keep is not None:
        on &= keep
    if on.sum() < int(s["min_depth_px"]):
        return dict(why="%d brim pixels with depth (%d needed)" % (int(on.sum()), int(s["min_depth_px"])))
    h = float(np.median(P[on, 2]))                             # the brim is flat: one height, robust to its noisy depth
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(np.vstack(contours))[:, 0, :].astype(float)
    d = (Rc @ cam.ray(hull[:, 0], hull[:, 1], np.ones(len(hull)))).T          # the outline's rays, base frame
    if np.any(d[:, 2] >= 0):
        return dict(why="its outline is above the horizon")
    c, r, rms = fit_circle((o + ((h - o[2]) / d[:, 2])[:, None] * d)[:, :2])
    res = dict(centre_xy=[float(c[0]), float(c[1])], radius_m=r, brim_z=h, rms_m=rms, depth_px=int(on.sum()))
    if rms > float(s["rms_max_m"]):
        return dict(res, why="its outline is %.1f mm off a circle (rms; %.1f allowed)" % (1000 * rms,
                                                                                         1000 * float(s["rms_max_m"])))
    if abs(r - float(s["radius_m"])) > float(s["radius_tol_m"]):
        return dict(res, why="its radius %.1f mm is not the brim's %.1f (+-%.1f)" % (
            1000 * r, 1000 * float(s["radius_m"]), 1000 * float(s["radius_tol_m"])))
    return res


def table_round(P: np.ndarray, centre, radius: float, brim_z: float, s: dict, keep: np.ndarray | None = None):
    """The table's height at the centre from the depth points in an annulus round the brim (table_annulus_m out from
    its radius, under it), scene_camera.table_height's fit; None with fewer than min_table_px."""
    from rammp_feeding.scene_camera import table_height
    a, b = (float(v) for v in s["table_annulus_m"])
    dist = np.hypot(P[:, 0] - centre[0], P[:, 1] - centre[1])
    sel = (dist > radius + a) & (dist < radius + b) & (P[:, 2] < brim_z - 0.005)
    if keep is not None:
        sel &= keep
    if sel.sum() < int(s["min_table_px"]):
        return None
    return table_height(P[sel], centre)


def read(rgb: np.ndarray, D: np.ndarray, cam, o: np.ndarray, Rc: np.ndarray, leave_out_px: np.ndarray | None = None,
         s: dict | None = None, detections: list | None = None) -> dict:
    """The container's brim from one wrist frame (RGB), its depth (mm, the depth camera's), the camera's model and its
    pose (o, Rc: the colour optical frame in the base frame). leave_out_px: the image's pixels whose depth is neither
    brim nor table (the utensil's region; the mask's outline is the model's whole, as the node's: a gap cut in it
    would cut its hull too). detections: the model's (detect), when already run. Never raises for a reason of its
    own -> dict(ok=True, centre_xy, radius_m, brim_z, table_z, rms_m, conf, ms) or dict(ok=False, why, ...)."""
    s = settings() if s is None else s
    t0 = time.time()
    try:
        dets = (detect(rgb, s["model"], float(s["conf"]), float(s["iou"]), s["input_hw_px"]) if detections is None
                else detections)
    except Exception as e:  # noqa: BLE001  (no model file, OpenCV unable to load it: the engine's fit instead)
        return dict(ok=False, why="the brim model did not run (%s: %s)" % (type(e).__name__, e))
    ms = round(1000 * (time.time() - t0))
    grab = [d for d in dets if d["name"] == "grabber"]
    if not grab:
        best_any = max((d["conf"] for d in dets), default=None)
        return dict(ok=False, ms=ms, why="no brim over conf %.2f%s" % (
            float(s["conf"]), "" if best_any is None else " (a lid at %.2f)" % best_any))
    best = max(grab, key=lambda d: d["conf"])
    pc = cam.depth_points(D)
    P = pc @ Rc.T + o
    uv = np.round(np.stack(cam.pixel(pc.T), 1)).astype(int)
    keep = None
    if leave_out_px is not None:
        from rammp_feeding.perception import _in
        keep = ~_in(leave_out_px, uv)
    r = ring(best["mask"], P, uv, pc[:, 2], cam, o, Rc, s, keep)
    r.update(conf=round(best["conf"], 3), ms=ms)
    if "why" in r:
        return dict(r, ok=False)
    tz = table_round(P, r["centre_xy"], r["radius_m"], r["brim_z"], s, keep)
    if tz is None:
        return dict(r, ok=False, why="too little table in depth round the brim")
    return dict(r, ok=True, table_z=tz)
