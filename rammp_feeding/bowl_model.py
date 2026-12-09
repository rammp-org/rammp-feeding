"""Learned food-bowl segmentation model (YOLO11n-seg, rammp_feeding/models/bowl_seg.pt).

Runs a per-robot TensorRT FP16 engine from /config/engines when built (build_bowl_engine), else PyTorch.
Mirrors fork_holder_model.py and returns robot.detect()-compatible SimpleNamespace(label, score, box, mask)
detections so scene_camera.py can use it as a fast (~5-25 ms) primary finder with automatic SAM3 fallback.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

IMGSZ = (416, 640)  # (h, w) matching 640x400 wrist & scene camera frames
ENGINE_DIR = "/config/engines"
WEIGHTS = Path(__file__).resolve().parent / "models" / "bowl_seg.pt"
CONF = 0.35
MIN_PIXELS = 200

_MODELS = {}
LOCK = threading.RLock()


def engine_path(engine_dir=ENGINE_DIR, weights=WEIGHTS) -> Path:
    import tensorrt
    import ultralytics

    weights = Path(weights)
    size = "x".join(str(v) for v in IMGSZ)
    key = f"{hashlib.sha256(weights.read_bytes()).hexdigest()} {size} {tensorrt.__version__} {ultralytics.__version__}"
    digest = hashlib.sha1(key.encode()).hexdigest()[:10]
    return Path(engine_dir) / f"{weights.stem}-gpu-{size}-fp16-{digest}.engine"


def build(weights=WEIGHTS, engine_dir=ENGINE_DIR, log=print) -> Path:
    """Export bowl_seg.pt to a TensorRT FP16 engine for this machine's GPU."""
    from ultralytics import YOLO

    out = engine_path(engine_dir, weights)
    os.makedirs(engine_dir, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="build-bowl-", dir=engine_dir))
    try:
        link = work / Path(weights).name
        link.symlink_to(Path(weights).resolve())
        log(f"building {out.name}: takes ~1-2 min")
        exported = YOLO(str(link), task="segment").export(format="engine", imgsz=list(IMGSZ), half=True, device=0)
        os.replace(exported, out)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    log(f"built {out}")
    return out


def load(weights=WEIGHTS, engine_dir=ENGINE_DIR, log=print):
    """Load TensorRT engine if built for this image & weights, else PyTorch weights."""
    with LOCK:
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor")
        os.environ.setdefault("USER", "rammp")
        from ultralytics import YOLO

        path = Path(weights)
        if engine_dir:
            try:
                eng = engine_path(engine_dir, weights)
            except ImportError:
                log("bowl model: no TensorRT here, running weights on torch")
            else:
                if eng.is_file():
                    path = eng
                else:
                    log(f"bowl model: no engine {eng}, running weights on torch (build_bowl_engine)")
        if path not in _MODELS:
            _MODELS[path] = YOLO(str(path), task="segment")
            log(f"bowl model: {path}")
        return _MODELS[path]


def _fill_outer(mask: np.ndarray) -> np.ndarray:
    """Fill interior holes of a rim/C-arc mask so bowl_at() & perception get the full solid bowl footprint."""
    u8 = mask.astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    u8 = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, k)
    cnts, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return mask
    out = np.zeros_like(u8)
    cv2.drawContours(out, [max(cnts, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)
    return out > 0


def detect(rgb: np.ndarray, conf: float = CONF, model=None, log=print) -> tuple[list, str]:
    """Run bowl_seg on RGB image -> (list of SimpleNamespace(label, score, box, mask), summary_str)."""
    model = model or load(log=log)
    result = model.predict(rgb[..., ::-1], imgsz=list(IMGSZ), conf=float(conf), retina_masks=True,
                           rect=False, verbose=False)[0]
    dets = []
    if result.masks is not None and len(result.boxes) > 0:
        scores = result.boxes.conf.cpu().numpy().tolist()
        masks_raw = result.masks.data.cpu().numpy()
        for sc, md in zip(scores, masks_raw):
            mb = md > 0.5
            if int(mb.sum()) < MIN_PIXELS:
                continue
            filled = _fill_outer(mb)
            ys, xs = np.nonzero(filled)
            if len(xs) == 0:
                continue
            box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
            dets.append(SimpleNamespace(label="bowl_model", score=float(sc), box=box, mask=filled))
    dets.sort(key=lambda d: -d.score)
    ms = sum(result.speed.values())
    said = f"{len(dets)} bowl(s) (best {dets[0].score:.2f})" if dets else "no bowl"
    return dets, f"{said}, {ms:.0f} ms"


def warm(model=None, log=print) -> None:
    with LOCK:
        detect(np.zeros((400, 640, 3), np.uint8), model=model, log=log)


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Build TensorRT engine for bowl_seg.pt and optionally test on images.")
    ap.add_argument("--weights", default=str(WEIGHTS))
    ap.add_argument("--engine-dir", default=ENGINE_DIR)
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--image", nargs="*", default=[])
    a = ap.parse_args()
    if a.engine_dir and not a.no_build:
        p = engine_path(a.engine_dir, a.weights)
        if p.is_file():
            print(f"already built: {p}")  # noqa: T201
        else:
            build(a.weights, a.engine_dir)
    if a.image:
        model = load(a.weights, a.engine_dir)
        warm(model)
        for f in a.image:
            bgr = cv2.imread(f)
            if bgr is None:
                raise SystemExit(f"cannot read {f}")
            t = time.monotonic()
            _, said = detect(bgr[..., ::-1], model=model)
            print(f"{f}: {said}, {1000 * (time.monotonic() - t):.0f} ms total")  # noqa: T201
