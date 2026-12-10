"""Offline previews: a drawn stand-in for a camera image, frame sequences written as PNG, GIF or
MP4, a frame pasted into a RammpUI screenshot, and frame timing. For the examples' preview.py
scripts and for checking a look without the robot. No ROS.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

# A stand-in scene, in px of a 640 x 360 image: (x0, y0, x1, y1, label, RGB). Its colours are
# the camera image's, not the UI's: the only raw colours allowed outside style.py, each marked
# "stand-in scene" (tests/test_style.py checks).
_ITEMS = (
    (70, 120, 160, 228, "food container", (200, 90, 60)),  # stand-in scene
    (200, 140, 260, 228, "can", (60, 140, 200)),  # stand-in scene
    (300, 110, 410, 228, "food container", (90, 180, 90)),  # stand-in scene
    (450, 150, 520, 228, "cup", (220, 220, 220)),  # stand-in scene
    (130, 262, 230, 340, "bowl", (180, 120, 200)),  # stand-in scene
    (380, 250, 470, 340, "cup", (230, 190, 80)),  # stand-in scene
)
_ROOM, _WALL, _SHELF = (46, 49, 56), (70, 74, 82), (150, 150, 152)  # stand-in scene


def stand_in(width: int = 640, height: int = 360, *, bgr: bool = False):
    """A dim two-shelf scene with six coloured objects, and their boxes: (image, [(xyxy, label)])
    with boxes in the image's pixels. Deterministic."""
    sx, sy = width / 640.0, height / 360.0
    img = np.zeros((height, width, 3), np.uint8)
    yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    img[:] = (np.array(_ROOM, np.float32) * (1.1 - 0.3 * yy)).astype(np.uint8)
    cv2.rectangle(img, (int(30 * sx), int(20 * sy)), (int(610 * sx), int(350 * sy)), _WALL, -1)
    for y in (232, 344):
        cv2.rectangle(
            img,
            (int(30 * sx), int(y * sy)),
            (int(610 * sx), int((y + 7) * sy)),
            _SHELF,
            -1,
        )
    boxes = []
    for x0, y0, x1, y1, label, rgb in _ITEMS:
        xyxy = (x0 * sx, y0 * sy, x1 * sx, y1 * sy)
        p0, p1 = (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3]))
        cv2.rectangle(img, p0, p1, rgb, -1)
        cv2.rectangle(img, p0, p1, tuple(int(v * 0.6) for v in rgb), max(1, int(2 * sx)))
        boxes.append((xyxy, label))
    return (img[..., ::-1].copy() if bgr else img), boxes


# A stand-in face for the wrist camera looking at the user (examples 07 and 08): a drawn
# head and shoulders, nothing like a real person. Camera-image colours, not the UI's.
_FACE_WALL, _SHIRT, _SKIN = (88, 96, 104), (70, 110, 150), (222, 184, 150)  # stand-in scene
_HAIR, _FEATURE, _LIPS = (90, 62, 44), (60, 42, 36), (176, 92, 84)  # stand-in scene
_MOUTH_IN, _METAL, _FOOD = (92, 30, 34), (196, 200, 206), (240, 150, 60)  # stand-in scene
_CUP, _DRINK = (236, 238, 240), (150, 92, 50)  # stand-in scene


def stand_in_face(
    width: int = 640,
    height: int = 360,
    *,
    near: float = 0.0,
    mouth: float = 0.0,
    item: str = "",
    loaded: bool = True,
    turn: float = 0.0,
    bgr: bool = False,
) -> np.ndarray:
    """The wrist camera's view of the user: a drawn head and shoulders. `near` 0..1 (the look
    pose to the stop in front of the mouth: the face grows), `mouth` 0..1 (closed to open),
    `item` "fork" (tines at the bottom of the image), "cup" (a rim) or "", `loaded`: a piece of
    food on the fork or a drink in the cup, `turn` -1..1 shifts the face sideways (the camera
    swinging round to it). Deterministic."""
    sx = width / 640.0
    img = np.zeros((height, width, 3), np.uint8)
    yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    img[:] = (np.array(_FACE_WALL, np.float32) * (1.08 - 0.25 * yy)).astype(np.uint8)
    k = 1.0 + 1.3 * min(max(near, 0.0), 1.0)  # how much bigger than at the look pose
    cx = width / 2.0 + turn * width * 0.9
    cy = height * (0.46 + 0.06 * (k - 1.0))
    hw, hh = 58 * sx * k, 76 * sx * k  # the head's half width and height

    def P(x, y):
        return int(round(x)), int(round(y))

    def A(a, b):
        return max(1, int(round(a))), max(1, int(round(b)))

    cv2.ellipse(img, P(cx, cy + hh * 2.25), A(hw * 2.4, hh * 1.35), 0, 0, 360, _SHIRT, -1)
    cv2.rectangle(
        img, P(cx - hw * 0.38, cy + hh * 0.5), P(cx + hw * 0.38, cy + hh * 1.1), _SKIN, -1
    )
    cv2.ellipse(img, P(cx, cy), A(hw, hh), 0, 0, 360, _SKIN, -1, cv2.LINE_AA)
    cv2.ellipse(img, P(cx, cy - hh * 0.25), A(hw * 1.04, hh * 0.85), 0, 180, 360, _HAIR, -1)
    for s in (-1, 1):
        cv2.circle(img, P(cx + s * hw * 0.38, cy + hh * 0.02), max(1, int(hw * 0.09)), _FEATURE, -1)
        cv2.line(
            img,
            P(cx + s * hw * 0.24, cy - hh * 0.2),
            P(cx + s * hw * 0.52, cy - hh * 0.17),
            _HAIR,
            max(1, int(hw * 0.06)),
        )
    m = min(max(mouth, 0.0), 1.0)
    mw, mh = hw * 0.34, max(hh * 0.03, hh * 0.2 * m)
    my = cy + hh * 0.52
    cv2.ellipse(img, P(cx, my), A(mw, mh + hh * 0.03), 0, 0, 360, _LIPS, -1, cv2.LINE_AA)
    cv2.ellipse(img, P(cx, my), A(mw * 0.8, mh), 0, 0, 360, _MOUTH_IN, -1, cv2.LINE_AA)
    bx = width / 2.0
    if item == "fork":
        t = max(1, int(5 * sx))
        for dx in (-16, -5, 6, 17):
            cv2.line(
                img, P(bx + dx * sx, height * 0.8), P(bx + dx * sx * 1.1, height + 2), _METAL, t
            )
        if loaded:
            cv2.rectangle(
                img, P(bx - 22 * sx, height * 0.72), P(bx + 22 * sx, height * 0.84), _FOOD, -1
            )
    elif item == "cup":
        cv2.ellipse(img, P(bx, height * 1.02), A(150 * sx, 58 * sx), 0, 180, 360, _CUP, -1)
        inside = _DRINK if loaded else _FACE_WALL
        cv2.ellipse(img, P(bx, height * 1.04), A(130 * sx, 44 * sx), 0, 180, 360, inside, -1)
    return img[..., ::-1].copy() if bgr else img


def write_png(frame: np.ndarray, path, *, bgr: bool = False) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), frame if bgr else cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    return path


def write_gif(
    frames,
    path,
    *,
    fps: float = 12.0,
    scale: float = 1.0,
    bgr: bool = False,
    palette=(0,),
    keep=(),
) -> Path:
    """An animated GIF (looping) of RGB frames, optionally scaled down to keep it small. One
    palette for the whole clip, so the bands do not flicker: made from the frames at the indices
    in `palette` (default the first; add frames whose colours the first lacks, e.g. a tint).
    `keep`: RGB colours the palette must hold although they cover few pixels (a status dot's
    style.SUCCESS), added to the palette's source as swatches."""
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pics = []
    for f in frames:
        f = f[..., ::-1] if bgr else f
        if scale != 1.0:
            f = cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        pics.append(Image.fromarray(np.ascontiguousarray(f)))
    picks = [pics[i] for i in palette] or pics[:1]
    w, sw = picks[0].width, 24 if keep else 0  # a swatch row per kept colour
    sheet = Image.new("RGB", (w, sum(p.height for p in picks) + sw * len(keep)))
    for k, p in enumerate(picks):
        sheet.paste(p, (0, k * picks[0].height))
    for k, rgb in enumerate(keep):
        y = sum(p.height for p in picks) + k * sw
        sheet.paste(tuple(int(v) for v in rgb), (0, y, w, y + sw))
    pal = sheet.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    q = [p.quantize(palette=pal, dither=Image.Dither.NONE) for p in pics]
    q[0].save(path, save_all=True, append_images=q[1:], duration=int(1000 / fps), loop=0)
    return path


def write_mp4(frames, path, *, fps: float = 24.0, bgr: bool = False) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f if bgr else cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()
    return path


def in_rammpui(frame: np.ndarray, screenshot, out, *, bgr: bool = False) -> Path | None:
    """`frame` pasted into a RammpUI screenshot's square camera panel (the 1080 x 1920 portrait
    layout: the image inside the white frame at x 50-1030, y 254-1234), scaled to fit as RammpUI
    does. None when the screenshot can't be read or is smaller."""
    shot = cv2.imread(str(screenshot))
    if shot is None:
        return None
    x0, y0, side = 50, 254, 980
    if shot.shape[0] < y0 + side or shot.shape[1] < x0 + side:
        return None
    fh, fw = frame.shape[:2]
    s = side / float(max(fh, fw))
    dw, dh = int(round(fw * s)), int(round(fh * s))
    f = frame if bgr else cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    big = cv2.resize(f, (dw, dh), interpolation=cv2.INTER_LINEAR)
    oy, ox = y0 + (side - dh) // 2, x0 + (side - dw) // 2
    shot[oy : oy + dh, ox : ox + dw] = big
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), shot)
    return out


def time_frames(fn, n: int = 60, warmup: int = 5) -> tuple[float, float, float]:
    """(median, p95, max) ms of n calls of fn() after `warmup` (text caches filled)."""
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append(1000.0 * (time.perf_counter() - t))
    ts.sort()
    return ts[len(ts) // 2], ts[min(n - 1, int(0.95 * n))], ts[-1]
