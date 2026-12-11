"""Scan sparkles: while the scan line sweeps, the object outlines it has just passed light up gold
and shed a few sparkles that twinkle and fade behind it, so the scan reads as "the robot is
seeing the shapes".

    Overlay(scanning=phase, scan_sparkles=True)                      # the defaults
    Overlay(scanning=phase, scan_sparkles=ScanSparkles(density=0.6))  # knobs; phase filled in

or as a layer, with its own phase: `Overlay(scanning=phase, layers=(ScanSparkles(phase),))`.
Through the Overlay field it is drawn only while scanning and never while a box is selected or
a countdown runs: the gold is ROLE_SCAN, which the style guide allows only while nothing is
selectable (docs/STYLE_GUIDE.md, "Yellow means one thing").

How it is drawn, every frame, from the image already in the frame (z between the image and the
scan line, so no extra data travels with the Overlay):

  edges     the shown image shrunk to `quality` px wide (160 / 200 / 240) and smoothed; Canny on
            its colour channels with thresholds from the frame's own gradients (the strongest
            KEEP_PCT % of pixels, never under FLOOR), so a flat wall has no edges, texture
            stays dark and a red box on a grey wall of the same brightness still has an outline.
            Kept while the shrunk image is unchanged (the feed redraws a camera frame several
            times): a memo keyed on its pixels, so the frame is the same with or without it
  glow      the edges at the line lit gold with a white core (upright edges fully, flat ones,
            which light along their whole length at once, less), fading over TRAIL behind it.
            The trail is lit on the edge map's grid and scaled up once as 8-bit light; only the
            rows round the line (the narrow glow and its core) are lit at full resolution
  sparkles  the image cut into CELL_PX cells (frame px, fixed on the screen); a cell crossed by
            enough edge (MIN_RUN: an outline, not a speck) is a site when a hash of (its cell,
            `seed`) says so. A site's sparkle sits at the gradient-weighted centroid of the edge
            in its cell, so it rides the edge as the camera moves and holds still (well under a
            pixel) under sensor noise; it is born just after the line passes, twinkles in place
            with its own phase and lives LIFE of a sweep. At most MAX_SPARKLES x density at
            once, each a four-ray glint: a small 8-bit sprite (its brightness in SPRITE_LEVELS
            steps) added, saturating, at its pixel

Everything is a function of the fields and the image: no clock, no random state, so a worker
process draws the same frame. Ages are in "phase units" (one sweep = 1.0), so the look keeps its
proportions whatever the scan period; at the fridge feed's 1.5 s, LIFE is 0.12 to 0.3 s.

No full-frame float temporaries: the light is 8-bit, and float work is on the edge map's grid or
the few rows round the line (on the Jetson each large temporary used to be page-faulted in again
every frame; malloc.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .style import ROLE_SCAN, WHITE

Z_SPARKLES = 5.0  # over the image (render.Z_IMAGE 0), under the scan line (render.Z_SCAN 10)

QUALITY = {"low": 160, "medium": 200, "high": 240}  # the edge image's width, px

# edges
KEEP_PCT = 10.0  # at most this % of the image's pixels (the strongest gradients) are edges
FLOOR = 50.0  # ... and none weaker than this (Sobel |gx| + |gy| of a 0..255 channel): flat walls.
# (60 before the edge image was made as now: it is smoother, a step's gradient ~12 % lower)
MIN_RUN = 0.7  # a cell's edge must be this many cell widths long: specks of texture are not
RUN_FADE = (0.8, 1.3)  # ... sparkles fade in from 0.8 to 1.3 x MIN_RUN

# the glow (fractions of the image height; the line crosses it once per sweep)
GLOW_W = 0.012  # the edge under the line: the glow's half width
GLOW_GAIN = 0.95
FLAT = 0.3  # ... a flat (horizontal) edge's share of it
CORE_W = 0.005  # ... its white core
CORE_GAIN = 0.45
TRAIL = 0.1  # the lit edge behind the line fades over this
TRAIL_GAIN = 0.85
STATIC_GAIN = 0.4  # reduced motion: every strong edge, still

# sparkles
CELL_PX = 20.0  # sites are picked per cell of this many px at 720
SELECT = 0.4  # at density 1, the chance a cell with an edge in it is a site
LIFE = (0.1, 0.26)  # a sparkle's life, in sweeps
DELAY = 0.05  # up to this long after the line passes: one edge's sparkles don't all start at once
ATTACK = 0.12  # of its life spent brightening
TWINKLE = 2.2  # twinkles per sweep (1.5 Hz at a 1.5 s sweep: well under 3 per second)
MAX_SPARKLES = 160  # at density 1
MAX_ANY = 300  # whatever the density
RAY_PX = 10.0  # a glint's ray length (1/e), px at 720
HALO_PX = 2.4  # its soft halo (sigma)
HALO_GAIN = 0.8
CORE_PX = 1.3  # its white core (sigma)
SPARK_GAIN = 1.9
SPRITE_LEVELS = 96  # a glint's brightness steps (its sprite is 8-bit, made once per step)


@dataclass(frozen=True)
class ScanSparkles:
    """Gold edge glow and sparkles behind the scan line (a layer). `phase`: the scan line's phase
    (Overlay.scanning; the Overlay field fills it in). `seed`: which cells are sites. `density`:
    sparkle count, 0 (the glow alone) to 2. `quality`: "low", "medium" or "high" (the edge
    image's width). `reduced_motion`: a still gold glow on the strong edges, no line glow, no
    particles. `enabled`: False draws nothing."""

    phase: float = 0.0
    seed: int = 0
    density: float = 1.0
    quality: str = "medium"
    reduced_motion: bool = False
    enabled: bool = True
    z: float = Z_SPARKLES

    def draw(self, canvas, layout) -> None:
        if not self.enabled:
            return
        x0, y0, x1, y1 = layout.shown
        sw, sh = x1 - x0, y1 - y0
        if sw < 16 or sh < 16:
            return
        roi = canvas.img[y0:y1, x0:x1]
        maps = _maps_of(roi, QUALITY.get(self.quality, 200))
        if maps is None:  # no edges
            return
        gold, white = canvas.c(ROLE_SCAN), canvas.c(WHITE)
        if self.reduced_motion:  # a still image: scaled up bicubic (sharper), clamped at 0
            still = cv2.resize(maps.soft * STATIC_GAIN, (sw, sh), interpolation=cv2.INTER_CUBIC)
            _add_light(roi, cv2.max(still, 0.0), [(0, sh, 0)], gold)
            return
        line = (self.phase % 1.0) * (sh - 1)
        stamp = _stamp(layout.s)
        lg, rows, lw = _gold_light(maps, line, sw, sh)
        _add_light(roi, lg, [(a, b, a) for a, b in _lit_rows(line, sh)], gold)
        _add_light(roi, lw, _spans(int(rows[0]), len(rows), sh), white)
        density = float(min(max(self.density, 0.0), 2.0))
        if density > 0.0:
            sites = maps.sites(sw, sh, layout.s, self.seed)
            spark = _alive(sites, self.phase, density, sh)
            if spark is not None:
                stamp.draw(roi, spark, gold, white)


def edge_strength(img: np.ndarray, *, bgr: bool, width: int = 200) -> np.ndarray:
    """The strong edges of `img` (H x W x 3 uint8) on a grid `width` px wide (float32, 0 off an
    edge, 0.5 to 1 on one, by its gradient): Canny on the shrunk, smoothed colour image with
    thresholds from its own gradients (the strongest KEEP_PCT %, at least FLOOR)."""
    return edge_maps(img, bgr, width)[0]


def edge_maps(img: np.ndarray, bgr: bool, width: int = 200):
    """(strength, upright, pull): edge_strength; the same weighted by how upright each edge is
    (1 vertical, 0 flat); and the gradient above Canny's low threshold, 0..1, everywhere (where
    in a cell the edge is: smooth, so steady under sensor noise, unlike the pixels Canny keeps).
    `bgr` does not change the result (every channel counts the same); it is kept for symmetry."""
    strength, upright, mag, hi, _, _ = _edges(_shrink(img, width))
    pull = np.clip((mag - 0.4 * hi) * (1.0 / (0.6 * hi)), 0.0, 1.0).astype(np.float32)
    return strength, upright, pull * pull


@dataclass(frozen=True)
class Sparkles:
    """The sparkles alive in one frame: positions in shown-image px, brightness 0..1, and the
    cell each sits in (its identity from frame to frame)."""

    x: np.ndarray
    y: np.ndarray
    a: np.ndarray
    cell: np.ndarray


def sparkle_sites(
    strength, sw, sh, phase, seed=0, density=1.0, s=1.0, *, pull=None
) -> Sparkles | None:
    """The sparkles alive at `phase` on an edge map (edge_strength) of an image shown sw x sh px
    in a frame of size scale `s` (frame height / 720). `pull`: where in its cell each sparkle
    sits (a smooth gradient map the edge map's size; default the edge map). Deterministic in
    (edges, phase, seed)."""
    density = float(min(max(density, 0.0), 2.0))
    if density <= 0.0:
        return None
    if pull is None:
        pull = strength
    on, idx = np.flatnonzero(strength), np.flatnonzero(pull)
    edge = (on, strength.ravel()[on].astype(np.float64))
    weights = (idx, pull.ravel()[idx].astype(np.float64))
    table = _site_table(strength.shape, edge, weights, sw, sh, s, seed)
    return _alive(table, phase, density, sh)


# ---------------------------------------------------------------- internals: edges


def _shrink(img: np.ndarray, width: int) -> np.ndarray:
    """`img` `width` px wide (at most its own), smoothed: halved by averaging 2 x 2 blocks, a
    5 x 5 Gaussian (sigma 1.1: OpenCV's fixed-point kernel), then a bilinear resize to the
    width. Steady under sensor noise and smooth as the camera moves (a sparkle on an upright
    edge moves with it), and cheap on the Jetson's OpenCV, where a bilinear resize of a
    3-channel 8-bit image takes 0.35 ms however small and of a 4-channel one 0.1 ms: the resize
    goes through RGBA. (The bilinear resize to twice the width and pyrDown used before cost
    0.9 ms there.)"""
    h, w = img.shape[:2]
    ww = int(min(width, w))
    wh = max(2, int(round(h * ww / float(w))))
    if w >= 4 and h >= 4:
        img = cv2.resize(
            img[: h // 2 * 2, : w // 2 * 2], (w // 2, h // 2), interpolation=cv2.INTER_AREA
        )
    rgba = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_RGB2RGBA)
    small = cv2.resize(rgba, (ww, wh), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(small, cv2.COLOR_RGBA2RGB)


def _edges(small: np.ndarray):
    """(strength, upright, mag, hi, on, v) of the shrunk image: edge_maps' first two, the
    gradient magnitude (int16, per pixel the largest channel's |gx| + |gy|), Canny's high
    threshold, and the edge pixels (flat indices) with their strengths.
    The gradients are integers (Sobel of uint8), so the KEEP_PCT threshold is read off a
    histogram: the same value np.partition gives, without sorting. Only the edge pixels (a few
    %) get float work."""
    gx = cv2.Sobel(small, cv2.CV_16S, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_16S, 0, 1, ksize=3)
    ax = np.abs(gx)
    mag = _channel_max(cv2.add(ax, np.abs(gy)))
    hi = _threshold(mag)
    on = np.flatnonzero(cv2.Canny(gx, gy, 0.4 * hi, hi))  # = Canny(small): its own Sobel
    m = mag.ravel()[on].astype(np.float32)
    v = np.minimum(m * (1.0 / (2.0 * hi)), 1.0) * 0.5 + 0.5
    strength = np.zeros(mag.shape, np.float32)
    upright = np.zeros(mag.shape, np.float32)
    strength.ravel()[on] = v
    axm = ax.reshape(-1, 3)[on].max(axis=1)  # the largest channel's |gx|, at the edges only
    upright.ravel()[on] = v * np.minimum(axm / (m + 1.0), 1.0)
    return strength, upright, mag, hi, on, v


def _threshold(mag: np.ndarray) -> float:
    """Canny's high threshold: the gradient KEEP_PCT % of pixels exceed (the q-th smallest, as
    np.partition gives it), at least FLOOR. Counted on a histogram of the pixels above FLOOR
    only: usually a few % of them, and below FLOOR the answer is FLOOR anyway."""
    flat = mag.ravel()
    q = int((1.0 - KEEP_PCT / 100.0) * (flat.size - 1))
    above = flat[flat > FLOOR]
    rank = q - (flat.size - len(above))  # the q-th smallest's rank among those above FLOOR
    if rank < 0:
        return FLOOR
    below = np.cumsum(np.bincount(above))
    return float(np.searchsorted(below, rank + 1))


def _pull(mag: np.ndarray, hi: float):
    """(flat indices, weights): the gradient above Canny's low threshold, 0..1 squared, where it
    is not 0 (edge_maps' `pull`, sparse)."""
    idx = np.flatnonzero(mag.ravel() > 0.4 * hi)
    w = np.minimum((mag.ravel()[idx] - 0.4 * hi) * (1.0 / (0.6 * hi)), 1.0)
    return idx, w * w


class _Maps:
    """One shrunk image's edge maps, their soft versions (blurred: the glow) and, per frame
    geometry and seed, its sparkle site table."""

    def __init__(self, strength, upright, mag, hi, on, v):
        self.shape = strength.shape
        self.edge = (on, v.astype(np.float64))
        self.pull = _pull(mag, hi)
        self.soft, soft_up = cv2.split(_soften(cv2.merge([strength, upright])))
        # under the line, an upright edge glows fully and a flat one (lit along its whole length
        # at once, doubling the line) only a little
        self.near = cv2.addWeighted(self.soft, FLAT, soft_up, 1.0 - FLAT, 0.0)
        self._sites: dict = {}

    def sites(self, sw, sh, s, seed):
        key = (sw, sh, round(float(s), 4), int(seed))
        if key not in self._sites:
            if len(self._sites) > 8:
                self._sites.clear()
            self._sites[key] = _site_table(self.shape, self.edge, self.pull, sw, sh, s, seed)
        return self._sites[key]


_MEMO: dict = {}  # width -> (the shrunk image, its _Maps or None): the last frame's


def _maps_of(roi: np.ndarray, width: int) -> _Maps | None:
    """_Maps of the shown image (None when it has no edges), reused while the shrunk image is the
    same pixel for pixel: the feed draws one camera frame several times (it redraws at 24 Hz for
    the scan line; cameras run at 10 to 30 Hz). A pure memo: same pixels, same maps."""
    small = _shrink(roi, width)
    last = _MEMO.get(width)
    if last is not None and last[0].shape == small.shape and np.array_equal(last[0], small):
        return last[1]
    edges = _edges(small)
    maps = _Maps(*edges) if len(edges[4]) else None
    _MEMO[width] = (small, maps)
    return maps


def _channel_max(img: np.ndarray) -> np.ndarray:
    """The largest of a 3-channel image's channels (cv2: 5x quicker than numpy's max(axis=2))."""
    a, b, c = cv2.split(img)
    return cv2.max(cv2.max(a, b), c)


def _soften(m: np.ndarray) -> np.ndarray:
    """An edge map blurred into soft lines (~5 px wide at 720 once scaled up), a 1 px line's
    peak brought back to its strength."""
    soft = cv2.GaussianBlur(m, (5, 5), 0.9)
    return np.minimum(soft * 2.2, 1.0, out=soft)


# ---------------------------------------------------------------- internals: sites


@dataclass(frozen=True)
class _Sites:
    """The phase-free part of sparkle_sites: per candidate cell (an edge long enough), where its
    sparkle sits, how strong its edge is, how far it has faded in, its hashes and its life."""

    used: np.ndarray
    cx: np.ndarray
    cy: np.ndarray
    power: np.ndarray
    fade: np.ndarray
    u1: np.ndarray
    u3: np.ndarray
    u4: np.ndarray
    u5: np.ndarray
    life: np.ndarray


_GRIDS: dict = {}


def _grid(wh, ww, sw, sh, s, seed):
    """The cell of every edge-map pixel (flat), its centre in shown-image px, the cell count and
    the cells' hashes: fixed per frame geometry, made once."""
    key = (wh, ww, sw, sh, round(float(s), 4), int(seed))
    if key not in _GRIDS:
        if len(_GRIDS) > 16:
            _GRIDS.clear()
        kx, ky = sw / float(ww), sh / float(wh)
        cell = CELL_PX * s
        ncx = int(np.ceil(sw / cell)) + 1
        n = ncx * (int(np.ceil(sh / cell)) + 1)
        fx = (np.arange(ww) + 0.5) * kx
        fy = (np.arange(wh) + 0.5) * ky
        cid = (fy // cell).astype(np.int64)[:, None] * ncx + (fx // cell).astype(np.int64)
        fxx = np.broadcast_to(fx, (wh, ww)).ravel()
        fyy = np.broadcast_to(fy[:, None], (wh, ww)).ravel()
        cells = np.arange(n)
        u = [_hash(cells % ncx, cells // ncx, seed, k) for k in range(5)]
        _GRIDS[key] = (cid.ravel(), fxx, fyy, n, kx / (MIN_RUN * cell), u)
    return _GRIDS[key]


def _site_table(shape, edge, weights, sw, sh, s, seed) -> _Sites | None:
    """The site table of an edge map `shape` (rows, columns) big. `edge`: its edge pixels (flat
    indices) and their strengths; `weights`: the same for the pull (where in its cell each
    sparkle sits)."""
    wh, ww = shape
    cid, fx, fy, n, per_px, u = _grid(wh, ww, sw, sh, s, seed)
    on, val = edge
    if len(on) == 0:
        return None
    c = cid[on]
    cnt = np.bincount(c, minlength=n)
    total = np.bincount(c, val, n)
    run = cnt * per_px  # how long the edge in the cell is, in MIN_RUN cells
    # a site needs an edge long enough (a whole outline crossing it, not a speck of texture);
    # whether it is picked doesn't depend on how strong: a strength wobbling with sensor noise
    # must not switch a sparkle on and off
    used = np.flatnonzero(run >= RUN_FADE[0])
    if len(used) == 0:
        return None
    power = total[used] / cnt[used]
    # ... and one whose edge is about that long fades in with its length, so sensor noise
    # moving it across the bar dims a sparkle rather than switching it
    fade = np.clip((run[used] - RUN_FADE[0]) / (RUN_FADE[1] - RUN_FADE[0]), 0.0, 1.0)
    on, wt = weights
    c = cid[on]
    sw_ = np.bincount(c, wt, n)[used] + 1e-9
    cx = np.bincount(c, wt * fx[on], n)[used] / sw_
    cy = np.bincount(c, wt * fy[on], n)[used] / sw_
    u1, u2, u3, u4, u5 = (h[used] for h in u)
    life = LIFE[0] + (LIFE[1] - LIFE[0]) * u2
    return _Sites(used, cx, cy, power, fade, u1, u3, u4, u5, life)


def _alive(t: _Sites | None, phase, density, sh) -> Sparkles | None:
    """The sparkles of site table `t` alive at `phase`."""
    if t is None:
        return None
    pick = t.u1 < SELECT * density
    line = (phase % 1.0) * (sh - 1)
    age = ((line - t.cy) / sh) % 1.0 - DELAY * t.u5  # born a little after the line passes
    alive = pick & (age >= 0.0) & (age < t.life)
    if not alive.any():
        return None
    idx = np.flatnonzero(alive)
    cap = int(min(MAX_ANY, round(MAX_SPARKLES * density)))
    if len(idx) > cap:
        idx = idx[np.argsort(t.u1[idx], kind="stable")[:cap]]
    k = age[idx] / t.life[idx]
    env = np.minimum(k / ATTACK, 1.0) * (1.0 - k) ** 1.5
    twinkle = 0.62 + 0.38 * np.cos(2.0 * np.pi * (age[idx] * TWINKLE + t.u3[idx]))
    a = env * twinkle * (0.55 + 0.45 * t.u4[idx]) * (0.5 + 0.5 * t.power[idx]) * t.fade[idx]
    return Sparkles(t.cx[idx], t.cy[idx], a, t.used[idx])


def _hash(a, b, seed: int, salt: int) -> np.ndarray:
    """A uniform [0, 1) per (a, b) integer pair, fixed by (seed, salt): splitmix64."""
    with np.errstate(over="ignore"):
        x = a.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        x ^= b.astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)
        x ^= np.uint64((int(seed) * 0x165667B19E3779F9 + int(salt) * 0x27D4EB2F165667C5) % 2**64)
        x ^= x >> np.uint64(30)
        x *= np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(27)
        x *= np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
    return (x >> np.uint64(11)).astype(np.float64) * (1.0 / 2**53)


# ---------------------------------------------------------------- internals: light


def _lit_rows(line: float, sh: int) -> list[tuple[int, int]]:
    """The row ranges the glow lights: from 4 TRAIL behind the line (the trail is down to 2 %
    there) to just past the line's glow, wrapped round the image (at most two ranges). The
    glints are drawn on their own (_Stamp.draw)."""
    back = int(np.ceil(4.0 * TRAIL * sh))
    fwd = int(np.ceil(2.5 * GLOW_W * sh)) + 2
    a, b = int(line) - back, int(line) + fwd + 1
    if b - a >= sh:
        return [(0, sh)]
    out = []
    if a < 0:
        out.append((sh + a, sh))
    if b > sh:
        out.append((0, b - sh))
    out.append((max(a, 0), min(b, sh)))
    return [(p, q) for p, q in out if q > p]


def _gold_light(maps: _Maps, line: float, sw: int, sh: int):
    """(lg, rows, lw): the gold light over the whole shown image (float32 sh x sw, 0..~1), and
    the white core's light on shown rows `rows` (consecutive, wrapping; float32 len(rows) x sw).

    The trail fades over TRAIL, many edge-map rows: it is lit on the edge map's grid and scaled
    up once. Round the line the light is sharp across rows (the glow, upright edges fully and
    flat ones FLAT; the ~3 px core), so those rows are lit one by one: the soft maps
    interpolated to each row (bilinear, cv2.resize's pixel centres) on the edge map's own
    columns, then widened (nothing is sharper across columns than the edge map). Float32 and
    one channel while scaling: on the Jetson's OpenCV that is 6x quicker than 8-bit colour."""
    wh = maps.soft.shape[0]
    yf = (np.arange(wh, dtype=np.float32) + 0.5) * (sh / float(wh)) - 0.5  # grid rows, shown px
    age = (-(yf - line) / sh) % 1.0  # how long ago the line passed the row, in sweeps
    trail = (GLOW_GAIN * TRAIL_GAIN) * np.exp(-age / TRAIL) * (age < 0.5)
    lg = cv2.resize(maps.soft * trail[:, None], (sw, sh), interpolation=cv2.INTER_LINEAR)
    rows = _band_rows(line, sh, wh)
    sy = np.clip((rows + 0.5) * (wh / float(sh)) - 0.5, 0.0, wh - 1.0)
    i0 = sy.astype(np.int64)
    i1 = np.minimum(i0 + 1, wh - 1)
    f = (sy - i0).astype(np.float32)[:, None]
    glow = maps.soft[i0] * (1.0 - f) + maps.soft[i1] * f
    near_glow = maps.near[i0] * (1.0 - f) + maps.near[i1] * f
    rr = (rows.astype(np.float32) - line) / sh
    dd = (rr + 0.5) % 1.0 - 0.5  # signed: < 0 above the line (passed)
    age = (-rr) % 1.0
    near = GLOW_GAIN * np.exp(-((dd / GLOW_W) ** 2))
    trail = (GLOW_GAIN * TRAIL_GAIN) * np.exp(-age / TRAIL) * (age < 0.5)
    band = np.maximum(near_glow * near[:, None], glow * trail[:, None])
    lg[rows] = cv2.resize(band, (sw, len(rows)), interpolation=cv2.INTER_LINEAR)
    c = np.flatnonzero(np.abs(dd) <= 3.0 * CORE_W)  # the core: e^-9 beyond (consecutive)
    core = near_glow[c] * (CORE_GAIN * np.exp(-((dd[c] / CORE_W) ** 2)))[:, None]
    lw = cv2.resize(core, (sw, len(c)), interpolation=cv2.INTER_LINEAR)
    return lg, rows[c], lw


def _band_rows(line: float, sh: int, wh: int) -> np.ndarray:
    """The shown rows round the line lit one by one: where the glow and its core are (2.5
    GLOW_W: the glow is under half a grey level beyond), and wide enough to cover the scaled-up
    trail's step at the line (2 edge-map rows)."""
    half = int(np.ceil(max(2.5 * GLOW_W * sh, 2.0 * sh / float(wh)))) + 1
    if 2 * half + 2 >= sh:
        return np.arange(sh)
    return np.arange(int(line) - half, int(line) + half + 2) % sh


def _spans(start: int, n: int, sh: int) -> list[tuple[int, int, int]]:
    """(a, b, k): the n consecutive rows from `start`, wrapping round sh rows, as image rows
    a..b holding rows k.. of a light array."""
    if start + n <= sh:
        return [(start, start + n, 0)]
    return [(start, sh, 0), (0, start + n - sh, sh - start)]


def _add_light(roi: np.ndarray, light: np.ndarray, spans, rgb) -> None:
    """Light (float32, 0..~1) in colour `rgb` added onto roi, saturating: for each (a, b, k) in
    `spans`, rows k.. of `light` onto roi's rows a..b. Coloured as 8-bit one channel at a time
    (convertScaleAbs rounds and saturates), then merged: on the Jetson's OpenCV that beats a
    3-channel lookup table or a per-channel multiply by 2 to 4 times."""
    for a, b, k in spans:
        part = light[k : k + b - a]
        add = cv2.merge([cv2.convertScaleAbs(part, alpha=float(c)) for c in rgb])
        dst = roi[a:b]
        cv2.add(dst, add, dst=dst)


class _Stamp:
    """A glint: four thin rays fading out and a soft halo in gold, a small core in white, as
    8-bit sprites, one per brightness step (made when first used). Added saturating, so where
    two glints overlap their light adds up as it would in float."""

    def __init__(self, s: float):
        ray_l = max(RAY_PX * s, 1.5)
        r = int(np.ceil(3.0 * ray_l))
        gold = np.zeros((2 * r + 1, 2 * r + 1), np.float64)
        for t in range(-r, r + 1):  # the rays: 1 px wide, a fading taper
            w = float(np.exp(-abs(t) / ray_l) * (1.0 - (abs(t) / (r + 1.0)) ** 2))
            if t:
                gold[r, r + t] += w
                gold[r + t, r] += w
        hs = max(HALO_PX * s, 0.8)
        hr = min(int(np.ceil(2.5 * hs)), r)
        dy, dx = np.mgrid[-hr : hr + 1, -hr : hr + 1]
        gold[r - hr : r + hr + 1, r - hr : r + hr + 1] += HALO_GAIN * np.exp(
            -(dx * dx + dy * dy) / (2 * hs * hs)
        )
        gold[r, r] += 1.0
        gold[gold <= 0.02] = 0.0
        cs = max(CORE_PX * s, 0.5)
        cr = min(int(np.ceil(2.0 * cs)), r)
        dy, dx = np.mgrid[-cr : cr + 1, -cr : cr + 1]
        white = np.zeros_like(gold)
        white[r - cr : r + cr + 1, r - cr : r + cr + 1] = np.exp(
            -(dx * dx + dy * dy) / (2 * cs * cs)
        )
        self.gold, self.white, self.r = gold, white, r
        self.reach = r + 1
        self._sprites: dict = {}

    def sprite(self, level: int, gold_rgb, white_rgb) -> np.ndarray:
        key = (level, tuple(gold_rgb), tuple(white_rgb))
        spr = self._sprites.get(key)
        if spr is None:
            amp = SPARK_GAIN * level / float(SPRITE_LEVELS)
            light = amp * (
                self.gold[..., None] * np.array(gold_rgb, np.float64)
                + self.white[..., None] * np.array(white_rgb, np.float64)
            )
            spr = np.clip(np.rint(light), 0, 255).astype(np.uint8)
            self._sprites[key] = spr
        return spr

    def draw(self, roi: np.ndarray, sp: Sparkles, gold_rgb, white_rgb) -> None:
        """Each sparkle's glint added onto roi (the shown image), centred on its pixel."""
        h, w = roi.shape[:2]
        r = self.r
        levels = np.rint(np.clip(sp.a, 0.0, 1.0) * SPRITE_LEVELS).astype(int).tolist()
        ys = np.floor(sp.y).astype(int).tolist()
        xs = np.floor(sp.x).astype(int).tolist()
        for y, x, q in zip(ys, xs, levels, strict=True):
            if q <= 0:
                continue
            ya, yb, xa, xb = max(y - r, 0), min(y + r + 1, h), max(x - r, 0), min(x + r + 1, w)
            if yb <= ya or xb <= xa:
                continue
            spr = self.sprite(q, gold_rgb, white_rgb)
            dst = roi[ya:yb, xa:xb]
            cv2.add(dst, spr[ya - y + r : yb - y + r, xa - x + r : xb - x + r], dst=dst)


_STAMPS: dict = {}


def _stamp(s: float) -> _Stamp:
    key = round(float(s), 3)
    if key not in _STAMPS:
        _STAMPS[key] = _Stamp(key)
    return _STAMPS[key]
