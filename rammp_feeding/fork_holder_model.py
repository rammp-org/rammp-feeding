"""The learned fork-holder detector: a YOLO11n segmentation model with three classes, the opening (the dark mouth in
the Fjork's blue top, what fork.find_sam3 asks SAM3 for), the Fjork's blue top and the whole holder (the stand with
the Fjork, or empty). Trained on the wrist camera's fork looks and bowl views from Snorlax (2026-12-04..08) mixed with
6,500 RAMMS renders; its training and results are in models/README.md. Not used by any finder yet.

It runs a TensorRT engine when one was built on this robot, else the weights on torch. An engine is specific to the
machine's GPU and the TensorRT version, so it is not in the image: it is built once per robot into engine_dir (the
mounted /config, the host's /srv/rammp_feeding/config) and reused after, as the kitchen engines' learned models are
(microwave's handle_model, microwave_grab's brim_engine). The file name carries the weights' hash, the input size and
the TensorRT and Ultralytics versions: new weights or a new image never load a stale engine, they run on torch until
the engine is rebuilt.

Build it ahead of a run, in the feeding container (with the GPU: docker's --runtime nvidia):
    ros2 run rammp_feeding build_fork_holder_engine
and run it on a saved frame:
    ros2 run rammp_feeding build_fork_holder_engine --image /runs/<run>/pick_fork/colour.jpg
"""

import hashlib
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

IMGSZ = (416, 640)  # the model's input, (h, w): the 640x400 wrist image letterboxed, as it was trained and exported
ENGINE_DIR = "/config/engines"
WEIGHTS = Path(__file__).resolve().parent / "models" / "fork_holder_seg.pt"
NAMES = ("opening", "fjork_top", "holder")  # its classes, in its order
CONF = 0.35  # its candidates from this score: chosen on 19 held-out real frames (2026-12-08); on 2026-12-09's 65
#   test frames it found the opening on 47 of 47 and nothing on the 8 without a holder (models/README.md)
MIN_PIXELS = 50  # a smaller mask is no detection

_MODELS = {}  # loaded models by file, kept for the process's life: loaded once
LOCK = threading.RLock()  # held while a model loads


def engine_path(engine_dir, weights=WEIGHTS):
    """Where the engine built from `weights` by this image's TensorRT lives. ImportError without TensorRT."""
    import tensorrt
    import ultralytics

    weights = Path(weights)
    size = "x".join(str(v) for v in IMGSZ)
    key = f"{hashlib.sha256(weights.read_bytes()).hexdigest()} {size} {tensorrt.__version__} {ultralytics.__version__}"
    digest = hashlib.sha1(key.encode()).hexdigest()[:10]
    return Path(engine_dir) / f"{weights.stem}-gpu-{size}-fp16-{digest}.engine"


def build(weights=WEIGHTS, engine_dir=ENGINE_DIR, log=print):
    """Export `weights` to a TensorRT FP16 engine for this machine's GPU. Returns the engine's path."""
    from ultralytics import YOLO

    out = engine_path(engine_dir, weights)
    os.makedirs(engine_dir, exist_ok=True)
    # Ultralytics writes its exports next to the weights: work on a link to them in a scratch directory
    work = Path(tempfile.mkdtemp(prefix="build-", dir=engine_dir))
    try:
        link = work / Path(weights).name
        link.symlink_to(Path(weights).resolve())
        log(f"building {out.name}: takes a few minutes")
        exported = YOLO(str(link), task="segment").export(format="engine", imgsz=list(IMGSZ), half=True, device=0)
        os.replace(exported, out)  # in one step: a reader never loads a half-written engine
    finally:
        shutil.rmtree(work, ignore_errors=True)
    log(f"built {out}")
    return out


def load(weights=WEIGHTS, engine_dir=ENGINE_DIR, log=print):
    """The model: its TensorRT engine from engine_dir when one was built for these weights and this image, else the
    weights on torch (the GPU when the container has it). engine_dir "": torch. Raises ImportError without
    Ultralytics, OSError without the weights."""
    with LOCK:
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor")
        os.environ.setdefault("USER", "rammp")
        from ultralytics import YOLO

        path = Path(weights)
        if engine_dir:
            try:
                engine = engine_path(engine_dir, weights)
            except ImportError:
                log("fork holder model: no TensorRT in this image, running the weights on torch")
            else:
                if engine.is_file():
                    path = engine
                else:
                    log(f"fork holder model: no engine {engine}, running the weights on torch (build_fork_holder_engine)")
        if path not in _MODELS:
            _MODELS[path] = YOLO(str(path), task="segment")  # an engine file does not say what its task is
            log(f"fork holder model: {path}")
        return _MODELS[path]


def best(candidates):
    """{class name: (score, mask)} of the best-scoring candidate of MIN_PIXELS per class, from [(class index, score,
    mask)]; a class without one is left out."""
    found = {}
    for cls, score, mask in candidates:
        name = NAMES[cls]
        if np.count_nonzero(mask) >= MIN_PIXELS and score > found.get(name, (-1.0, None))[0]:
            found[name] = (float(score), mask)
    return found


def masks(rgb, model=None, log=print):
    """The model on wrist image `rgb` (H x W x 3, RGB): ({class name: (score, mask)} with the best of each class it
    found, what it found in words)."""
    model = model or load(log=log)
    # Ultralytics takes numpy images as BGR
    result = model.predict(rgb[..., ::-1], imgsz=list(IMGSZ), conf=CONF, retina_masks=True, rect=False, verbose=False)[0]
    candidates = []
    if result.masks is not None:
        candidates = list(zip(result.boxes.cls.int().tolist(), result.boxes.conf.tolist(),
                              result.masks.data.cpu().numpy().astype(bool), strict=True))
    found = best(candidates)
    ms = sum(result.speed.values())
    said = ", ".join(f"{n} {found[n][0]:.2f} ({np.count_nonzero(found[n][1])} px)" for n in NAMES if n in found)
    return found, f"{said or 'nothing'}; {len(candidates)} candidate(s), {ms:.0f} ms"


def warm(model=None, log=print):
    """Load the model and run it once: the first inference is far slower than the rest (CUDA and TensorRT start up)."""
    with LOCK:
        masks(np.zeros((400, 640, 3), np.uint8), model, log)


def main():
    """Build the engine the node would use, unless it is there already; with --image, then run it on saved frames."""
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--weights", default=str(WEIGHTS))
    ap.add_argument("--engine-dir", default=ENGINE_DIR, help='"": no engine, the weights on torch')
    ap.add_argument("--no-build", action="store_true", help="use the engine only if it is built already")
    ap.add_argument("--image", nargs="*", default=[], help="wrist colour frames to run the model on")
    a = ap.parse_args()
    if a.engine_dir and not a.no_build:
        path = engine_path(a.engine_dir, a.weights)
        if path.is_file():
            print(f"already built: {path}")  # noqa: T201 (a command-line tool)
        else:
            build(a.weights, a.engine_dir)
    if a.image:
        import cv2

        model = load(a.weights, a.engine_dir)
        warm(model)
        for f in a.image:
            bgr = cv2.imread(f)
            if bgr is None:
                raise SystemExit(f"cannot read {f}")
            t = time.monotonic()
            _, said = masks(bgr[..., ::-1], model)
            print(f"{f}: {said}, {1000 * (time.monotonic() - t):.0f} ms in all")  # noqa: T201
