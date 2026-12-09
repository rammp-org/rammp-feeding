"""The fork's block and its holder found by their blue tops and their CAD outlines (utensil.pick.finder: blue or
blue_sam3; the put-back's look: utensil.pick.back_look). numpy and scipy only. Off by default.

The parts (fjork_uncut, blender/params.py and the STLs): the block's top 1.6 mm is printed blue, and the holder's lip
carries a 1.5 mm blue band. Seen from above:

  the opening   the dark mouth inside the block's blue top. Its blue/black edge is where the blue layers end in the
                mouth's 45 deg chamfer: 54.7 x 28.0 mm, 1.6 mm under the block's top (the mouth's outline at the top is
                57.8 x 31.1; the socket's walls 50.8 x 24.1)
  the lip       the holder's rim round the block: a blue band, outer edge 95.6 x 72.1 mm, inner 85.6 x 62.0, its top
                1.5 mm under the block's top, its centre 11.965 mm from the opening's toward the notch (+y, where the
                fork leaves); the notch breaks the +y side for 37.8 mm

The finder, on one colour frame and a depth image aligned to it (the camera's frame throughout; `up` the base's +z in
it, from the arm's kinematics):

  blue          the frame white-balanced by its own grey world, then each pixel's blue chroma B - max(R, G), and the
                same over B (brightness-free: the OAK sees the parts half as bright as a phone does, and greener). The
                candidates are the connected regions over blue_min of the second: a loose cut that keeps both cameras'
                blue, and lets in other blue things; the geometry below is what tells them apart
  height        the depth of the region's pixels (eroded off its edges) along `up`: the plane it lies in. Too few
                valid pixels: the height is the size's instead (below)
  edges         the region's outline to a part of a pixel: where the first chroma (linear in a blurred edge) crosses
                half the region's own median, the level set per region (so per camera and light)
  fit           the outline's points laid on the plane at each feature's own height; the CAD's edges (a set of
                segments, the rounded corners left out) placed on them by robust least squares over x, y and the turn,
                both ways round (the lip's offset or the notch says which); then once more with the scale free
  gates         refused unless: the fitted outline is the CAD's at the measured depth (scale within scale_tol: the
                blue plate, tape and other blue things); its points lie within max_rms_mm of the CAD's edges; every
                side is seen along min_support of its length; the whole outline (the notch aside) is in the image,
                margin_px from its edge and from any blank part of it (a rectified frame's black border, rows hidden by
                the held fork: occluded_rows)
  height used   depth's where it has enough points and agrees with the size's within height_tol_mm (the scale gate),
                the size's (the depth's height over the fitted scale) where depth has too few points; refused where
                they disagree. Depth agreed with the CAD on the real frames and a mask's size did not, so the depth's
                is taken when both are there; the size's is the fallback and the check

Each answer carries a confidence (0..1: the worst side's support times how well the points lie on the CAD's edges)
and, refused, the reason.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

# ------------------------------------------------------------------ the CAD (metres; x long side, y toward the notch, z up)
MOUTH = (0.0560, 0.0290)                # the mouth's blue edge as seen: between the chamfer's top (57.8 x 31.1 at the
MOUTH_Z = -0.0008                       # top) and the blue/black line 1.6 mm down (54.7 x 28.0); renders read it at
                                        # the line, the OAK 4 % larger (the chamfer's blue goes dark): the middle
RIM_Y = 0.011965                        # the lip's centre from the opening's, toward the notch
RIM_Z = -0.0015                         # the lip's top under the block's top
LIP_OUT = (0.0958, 0.0721)              # the lip's blue band seen from above: outer edge (the empty holder's) ...
LIP_IN = (0.0856, 0.0620)               # ... inner edge (the band's foot in the funnel)
LIP_EDGE_Z = -0.0008                    # both edges: the band's middle, under the lip's top
NOTCH_HALF = 0.0189                     # the notch: no lip on the +y side for |x| under this
CORNER_MOUTH, CORNER_OUT, CORNER_IN = 0.0045, 0.0065, 0.0050   # corners left out of the fit (rounded in the part)
MOUTH_TOP = (0.0578, 0.03113)          # the mouth's outline at the block's top: what must be in the image
SOCKET_DEPTH = 0.038                    # the block's top down to the socket's floor (INSERT 36 + SOCK_FLOOR_GAP 2)
LIP_OUT_SEATED = (0.0946, 0.0713)       # ... with the block seated (the renders read 93.6 x 70.6, the OAK about 95)

DEFAULTS = dict(blue_min=0.12, dark_min=12.0, min_px=150, max_candidates=6, close_px=2, max_rms_mm=1.35,
                scale_tol=0.18, height_tol_mm=25.0, min_support=0.40, margin_px=4, min_depth_px=80, occluded_rows=0,
                range_m=(0.10, 0.80))


@dataclass
class Found:
    """What a finder answers, in the camera's frame (metres). ok False: why says why, the rest is the best try's."""
    ok: bool
    why: str = ""
    confidence: float = 0.0
    centre: np.ndarray | None = None    # the opening's centre on the block's top / the lip's centre on its top
    long_axis: np.ndarray | None = None  # along the long side (unit; its sign is the y axis' below)
    y_axis: np.ndarray | None = None    # across it, toward the notch (direction_known: else either way)
    normal: np.ndarray | None = None    # up, out of the part
    direction_known: bool = False
    height_m: float = float("nan")      # the camera to the top's plane, along up
    height_from: str = ""               # depth | size
    height_depth_m: float = float("nan")
    height_size_m: float = float("nan")
    scale: float = float("nan")         # the outline's fitted size over the CAD's, at the depth's height
    rms_mm: float = float("nan")
    support: float = 0.0                # the least-seen side's share of its length
    candidates: int = 0
    time_s: float = 0.0
    corners_px: list = field(default_factory=list)   # the fitted main outline in the image (mouth / lip outer)
    tried: list = field(default_factory=list)        # each candidate's outcome

    def to_json(self) -> dict:
        def v(a):
            return None if a is None else [round(float(x), 6) for x in a]
        return dict(ok=self.ok, why=self.why, confidence=round(self.confidence, 3), centre=v(self.centre),
                    long_axis=v(self.long_axis), y_axis=v(self.y_axis), normal=v(self.normal),
                    direction_known=self.direction_known, height_m=_r(self.height_m), height_from=self.height_from,
                    height_depth_m=_r(self.height_depth_m), height_size_m=_r(self.height_size_m),
                    scale=_r(self.scale), rms_mm=_r(self.rms_mm), support=round(self.support, 3),
                    candidates=self.candidates, time_s=round(self.time_s, 4),
                    corners_px=[[round(float(a), 1) for a in c] for c in self.corners_px], tried=self.tried)


def _r(x: float, n: int = 5):
    return None if x is None or not math.isfinite(x) else round(float(x), n)


# ------------------------------------------------------------------ the models: segments in the object frame
def _rect(cx, cy, L, W, z, feat, r, notch: str = "", gate: bool = True) -> list:
    """A rectangle's four sides, each r short of the corners, as (a, b, z, feature, gated) segments; notch "split": the
    +y side split round |x| < NOTCH_HALF (those two pieces never gated), "drop": no +y side. gated: its support is one
    of the refusal's checks."""
    x0, x1, y0, y1 = cx - L / 2, cx + L / 2, cy - W / 2, cy + W / 2
    s = [((x0 + r, y0), (x1 - r, y0), gate), ((x1, y0 + r), (x1, y1 - r), gate), ((x0, y0 + r), (x0, y1 - r), gate)]
    if notch == "split":
        s += [((x0 + r, y1), (cx - NOTCH_HALF, y1), False), ((cx + NOTCH_HALF, y1), (x1 - r, y1), False)]
    elif notch != "drop":
        s += [((x0 + r, y1), (x1 - r, y1), gate)]
    return [(np.array(a, float), np.array(b, float), z, feat, g) for a, b, g in s]


def rim_model() -> list:
    """The empty holder's lip, its outer edge only (the inner one moves with the view, as the funnel shows or not): the
    band's middle all round, the notch's side in two pieces, never gated."""
    return _rect(0.0, 0.0, *LIP_OUT, LIP_EDGE_Z, 1, CORNER_OUT, notch="split")


def model(kind: str) -> list:
    """The CAD's visible blue edges for a finder: (a, b, z, feature) segments. opening: origin the mouth's centre on the
    block's top (features 0 the mouth, 1 the lip's outer edge); rim: origin the lip's centre on its top (1 outer, 2
    inner)."""
    if kind == "opening":                               # (the notch side left out: the fork, its tape, and a step
        return (_rect(0.0, 0.0, *MOUTH, MOUTH_Z, 0, CORNER_MOUTH) +     # in the real lip there the CAD does not have)
                _rect(0.0, RIM_Y, *LIP_OUT_SEATED, RIM_Z + LIP_EDGE_Z, 1, CORNER_OUT, notch="drop", gate=False))
    if kind == "rim":                                   # (the outer edge only: the inner one moves with the view, as
        return rim_model()
    raise ValueError(kind)


# ------------------------------------------------------------------ the image
def blueness(rgb: np.ndarray, dark_min: float = 12.0) -> tuple[np.ndarray, np.ndarray]:
    """(linear, ratio): the grey-world white-balanced frame's B - max(R, G), and that over B (0 where B is under
    dark_min: black has no colour)."""
    f = rgb.astype(np.float32)
    v = f.max(2)
    ok = (v > 20) & (v < 250)
    m = f[ok].mean(0) if ok.sum() > 100 else f.reshape(-1, 3).mean(0)
    g = np.clip(m.mean() / np.maximum(m, 1e-3), 0.5, 2.0)
    w = f * g
    lin = w[..., 2] - np.maximum(w[..., 0], w[..., 1])
    ratio = np.where(w[..., 2] > dark_min, lin / np.maximum(w[..., 2], 1.0), 0.0)
    return lin, ratio


def blank(rgb: np.ndarray, rows: int = 0) -> np.ndarray:
    """The parts of the frame that show nothing: all-black regions touching its edge (a rectified frame's border,
    blanked rows) and the bottom `rows` (hidden by the held fork)."""
    from scipy.ndimage import label
    z = rgb.max(2) <= 2
    lab, n = label(z)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    out = np.isin(lab, edge[edge > 0])
    if rows > 0:
        out[-int(rows):] = True
    return out


def _subpixel(c: np.ndarray, t: float, band: np.ndarray) -> np.ndarray:
    """Where c crosses t between 4-neighbours inside band, interpolated: (N, 2) points (u, v)."""
    out = []
    a, b = c[:, :-1] - t, c[:, 1:] - t
    v, u = np.nonzero((a * b < 0) & (band[:, :-1] | band[:, 1:]))
    if len(u):
        f = a[v, u] / (a[v, u] - b[v, u])
        out.append(np.stack([u + f, v.astype(float)], 1))
    a, b = c[:-1] - t, c[1:] - t
    v, u = np.nonzero((a * b < 0) & (band[:-1] | band[1:]))
    if len(u):
        f = a[v, u] / (a[v, u] - b[v, u])
        out.append(np.stack([u.astype(float), v + f], 1))
    return np.concatenate(out) if out else np.zeros((0, 2))


# ------------------------------------------------------------------ the plane
def _basis(n: np.ndarray):
    """Two unit axes in the plane normal to n, right-handed with it (e1 x e2 = n)."""
    e1 = np.array([1.0, 0.0, 0.0]) - n * n[0]
    if np.linalg.norm(e1) < 0.3:
        e1 = np.array([0.0, 1.0, 0.0]) - n * n[1]
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def _rays(uv: np.ndarray, K: np.ndarray) -> np.ndarray:
    return np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))], 1)


def _on_plane(uv, K, n, h):
    """Pixels' rays met with the plane n.X = -h (camera frame)."""
    r = _rays(uv, K)
    d = r @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        return r * (-h / d)[:, None]


def _to_px(X, K):
    z = np.maximum(X[:, 2], 1e-6)
    return np.stack([K[0, 0] * X[:, 0] / z + K[0, 2], K[1, 1] * X[:, 1] / z + K[1, 2]], 1)


# ------------------------------------------------------------------ the fit
def _place(segs, x):
    """The segments placed by x = (tx, ty, yaw, log scale) in the plane's 2D frame: a, b (S, 2), unit normals (S, 2)."""
    c, s_ = math.cos(x[2]), math.sin(x[2])
    R = np.array([[c, -s_], [s_, c]])
    k = math.exp(x[3])
    A = np.array([sg[0] for sg in segs]) @ R.T * k + x[:2]
    B = np.array([sg[1] for sg in segs]) @ R.T * k + x[:2]
    d = (B - A) / np.linalg.norm(B - A, axis=1)[:, None]
    return A, B, np.stack([-d[:, 1], d[:, 0]], 1)


def _assign(P, segs, x, gate):
    """Each point's nearest segment within gate (its projection inside it), -1 where none: (index, distance)."""
    A, B, N = _place(segs, x)
    D = B - A
    L2 = (D ** 2).sum(1)
    t = ((P[:, None, :] - A[None]) * D[None]).sum(2) / L2[None]
    inside = (t >= -0.02) & (t <= 1.02)
    dist = np.abs(((P[:, None, :] - A[None]) * N[None]).sum(2))
    dist = np.where(inside, dist, np.inf)
    k = np.argmin(dist, 1)
    d = dist[np.arange(len(P)), k]
    k = np.where(d <= gate, k, -1)
    return k, d


class _Fit:
    """The CAD's segments fitted to an outline's points on the plane: the points (uv) are laid on the plane at each
    segment's own height (zs: its offset along up from the plane at height h)."""

    def __init__(self, uv, K, n, e1, e2, h, segs):
        self.uv, self.K, self.n, self.e1, self.e2, self.segs = uv, K, n, e1, e2, segs
        self.zs = sorted({sg[2] for sg in segs})
        self.seg_z = np.array([self.zs.index(sg[2]) for sg in segs])
        self.set_height(h)

    def set_height(self, h):
        self.h = h
        self.P = []
        for z in self.zs:                               # (a feature z above the plane: nearer the camera by z)
            X = _on_plane(self.uv, self.K, self.n, h - z)
            self.P.append(np.stack([X @ self.e1, X @ self.e2], 1))
        self.Pm = self.P[len(self.zs) // 2]

    def points(self, k):
        """Each assigned point at its segment's height."""
        out = np.zeros((len(k), 2))
        for i in range(len(self.zs)):
            sel = (k >= 0) & (self.seg_z[np.maximum(k, 0)] == i)
            out[sel] = self.P[i][sel]
        return out

    def run(self, x0, free_scale=False, gates=(0.006, 0.003, 0.002, 0.002)):
        from scipy.optimize import least_squares
        x = np.array(x0, float)
        k = None
        for g in gates:
            k, _ = _assign(self.Pm if k is None else self.points(np.maximum(k, 0)), self.segs, x, g)
            if (k >= 0).sum() < 20:
                return x, k, np.inf
            sel = k >= 0
            ks = k[sel]

            def res(xx):
                P = self.points(k)[sel]
                A, _, N = _place(self.segs, xx if free_scale else np.r_[xx, x[3]])
                return ((P - A[ks]) * N[ks]).sum(1)

            x0_ = x if free_scale else x[:3]
            r = least_squares(res, x0_, loss="soft_l1", f_scale=0.0006, x_scale=[0.002, 0.002, 0.02] +
                              ([0.01] if free_scale else []))
            x = r.x if free_scale else np.r_[r.x, x[3]]
        k, d = _assign(self.points(np.maximum(k, 0)), self.segs, x, 0.002)
        sel = k >= 0
        rms = float(np.sqrt(np.mean(np.minimum(d[sel], 0.002) ** 2))) if sel.any() else np.inf
        return x, k, rms

    def cost(self, x):
        """Truncated: the mean of each point's squared distance from the CAD's edges, at most 3 mm."""
        k, d = _assign(self.Pm, self.segs, x, 0.003)
        return float(np.mean(np.where(k >= 0, d, 0.003) ** 2))

    def support(self, x, k, gated=False):
        """Per feature: the least share of a side's length with a point within 1 mm of it (gated: of its gated sides)."""
        A, B, N = _place(self.segs, x)
        P = self.points(np.maximum(k, 0))
        out = {}
        for i, (_, _, _, f, g) in enumerate(self.segs):
            if gated and not g:
                continue
            L = float(np.linalg.norm(B[i] - A[i]))
            p = P[k == i]
            if L < 0.004:
                continue
            t = (p - A[i]) @ ((B[i] - A[i]) / L)
            bins = np.zeros(max(1, int(L / 0.001)), bool)
            idx = np.clip((t / 0.001).astype(int), 0, len(bins) - 1)
            bins[idx[(t >= 0) & (t <= L)]] = True
            out[f] = min(out.get(f, 1.0), float(bins.mean()))
        return out

    def to_cam(self, x, p2, z=0.0):
        """Points of the object frame (2D, at height z over the plane) in the camera's frame."""
        c, s_ = math.cos(x[2]), math.sin(x[2])
        q = (np.atleast_2d(p2) @ np.array([[c, -s_], [s_, c]]).T) * math.exp(x[3]) + x[:2]
        return q[:, :1] * self.e1 + q[:, 1:] * self.e2 + (z - self.h) * self.n


def _notch(F, x, region, ox, oy, K) -> tuple[float, float]:
    """The share of the lip band's centre line in the blue region on its +y side and on its -y side, over the notch's
    middle (|x| under 14 mm): the notch's side reads low."""
    mid = (LIP_OUT[1] + LIP_IN[1]) / 4
    xs = np.linspace(-0.014, 0.014, 15)
    out = []
    for sgn in (1.0, -1.0):
        uv = _to_px(F.to_cam(x, np.stack([xs, np.full_like(xs, sgn * mid)], 1), LIP_EDGE_Z), K) - [ox, oy]
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = (u >= 0) & (v >= 0) & (u < region.shape[1]) & (v < region.shape[0])
        out.append(float(region[v[ok], u[ok]].sum() / len(xs)))
    return out[0], out[1]


def _segment_samples(segs, step=0.002):
    out = []
    for a, b, z, f, _ in segs:
        n = max(2, int(np.linalg.norm(b - a) / step) + 1)
        for t in np.linspace(0, 1, n):
            out.append((a + t * (b - a), z, f))
    return out


# ------------------------------------------------------------------ the finders
def find_opening(rgb, depth_m, K, up=None, **kw) -> Found:
    """The opening in the block's blue top (the block seated in its holder)."""
    return _find("opening", rgb, depth_m, K, up, kw)


def find_rim(rgb, depth_m, K, up=None, **kw) -> Found:
    """The empty holder's blue lip."""
    return _find("rim", rgb, depth_m, K, up, kw)


def _find(kind, rgb, depth_m, K, up, kw) -> Found:
    from scipy.ndimage import binary_closing, binary_dilation, binary_erosion, binary_fill_holes, find_objects, \
        gaussian_filter, label
    t0 = time.perf_counter()
    m = dict(DEFAULTS, **{k: v for k, v in kw.items() if v is not None})
    K = np.asarray(K, float)
    H, W = rgb.shape[:2]
    n = np.array([0.0, 0.0, -1.0]) if up is None else np.asarray(up, float) / np.linalg.norm(up)
    e1, e2 = _basis(n)
    lin, ratio = blueness(rgb, float(m["dark_min"]))
    lin = gaussian_filter(lin, 0.6)
    bad = blank(rgb, int(m["occluded_rows"]))
    mg = int(m["margin_px"])
    bad_m = binary_dilation(bad, iterations=mg) if bad.any() else bad
    bad_m[:mg], bad_m[-mg:], bad_m[:, :mg], bad_m[:, -mg:] = True, True, True, True
    blue = (ratio > float(m["blue_min"])) & ~bad
    joined = binary_closing(blue, iterations=int(m["close_px"]), border_value=0) | blue   # (the block's top and the
    lab, nl = label(joined, structure=np.ones((3, 3)))                                    # lip, across the dark gap)
    if nl == 0:
        return Found(False, "nothing blue in view", time_s=time.perf_counter() - t0)
    areas = np.bincount(lab.ravel())[1:]
    order = [i + 1 for i in np.argsort(-areas) if areas[i] >= int(m["min_px"])][:int(m["max_candidates"])]
    D = None if depth_m is None else np.asarray(depth_m, float)
    segs = model(kind)
    feats = sorted({sg[3] for sg in segs if sg[4]})
    main = 0 if kind == "opening" else 1
    best, tried = None, []
    boxes = find_objects(lab)
    for li in order:
        sl = boxes[li - 1]
        pad = 6
        y0, y1 = max(0, sl[0].start - pad), min(H, sl[0].stop + pad)
        x0_, x1_ = max(0, sl[1].start - pad), min(W, sl[1].stop + pad)
        reg = lab[y0:y1, x0_:x1_] == li
        L = lin[y0:y1, x0_:x1_]
        Lr = L[reg & blue[y0:y1, x0_:x1_]]               # (the region's own blue: the level of its outline; darker
        lvl = float(np.percentile(Lr[Lr > 0.2 * np.percentile(Lr, 99)], 75))   # bluish things are out, even where
        comp = (L > 0.5 * lvl) & binary_dilation(reg, iterations=2)       # they are most of it: a dark bluish pocket)
        if comp.sum() < int(m["min_px"]):
            tried.append(dict(px=int(comp.sum()), why="too small once dark bluish pixels are out"))
            continue
        closed = binary_closing(comp, iterations=int(m["close_px"]), border_value=0) | comp
        vv, uu = np.nonzero(comp)
        uvc = np.stack([uu + x0_, vv + y0], 1).astype(float)
        why = None
        # --- the plane's height: depth on the region (eroded off its edges), along up
        core = binary_erosion(comp, iterations=2)
        h_d, nd = float("nan"), 0
        if D is not None:
            cv, cu = np.nonzero(core)
            z = D[cv + y0, cu + x0_]
            good = np.isfinite(z) & (z > 0)
            if good.sum():
                X = _rays(np.stack([cu[good] + x0_, cv[good] + y0], 1).astype(float), K) * z[good][:, None]
                hh = -(X @ n)
                med = np.median(hh)
                hh = hh[np.abs(hh - med) < 0.01]
                nd = len(hh)
                if nd >= int(m["min_depth_px"]):
                    h_d = float(np.median(hh))
        # --- where the fit starts
        if kind == "opening":
            filled = binary_fill_holes(closed)
            holes, nh = label(filled & ~closed)
            if nh == 0 or int(np.bincount(holes.ravel())[1:].max()) < 40:
                # Bridge wider gaps where the fork's neck/stem breaks the blue rim into a C-shape at oblique views
                for k_close in (6, 10, 14):
                    bridged = binary_closing(comp, iterations=k_close, border_value=0) | comp
                    filled2 = binary_fill_holes(bridged)
                    holes2, nh2 = label(filled2 & ~bridged)
                    if nh2 > 0 and int(np.bincount(holes2.ravel())[1:].max()) >= 40:
                        holes, nh = holes2, nh2
                        break
            if nh == 0:
                tried.append(dict(px=int(comp.sum()), why="no dark opening inside the blue"))
                continue
            ha = np.bincount(holes.ravel())[1:]
            if ha.max() < 40:
                tried.append(dict(px=int(comp.sum()), why="no dark opening of any size inside the blue"))
                continue
            hv, hu = np.nonzero(holes == int(np.argmax(ha)) + 1)
            start_uv = np.stack([hu + x0_, hv + y0], 1).astype(float)
            ref_area = MOUTH[0] * MOUTH[1]
        else:
            start_uv = uvc
            ref_area = LIP_OUT[0] * LIP_OUT[1] - LIP_IN[0] * LIP_IN[1]
        h0 = h_d
        if not math.isfinite(h0) and kind == "rim":     # (the lip's size alone misreads its height by up to 6 %)
            tried.append(dict(px=int(comp.sum()), why="the lip has %d depth pixels (at least %d): its height is not known"
                              % (nd, int(m["min_depth_px"]))))
            continue
        if not math.isfinite(h0):                       # (no depth: the height its area in the image gives)
            r = _rays(start_uv, K)
            cosn = abs(float(np.mean(r, 0) @ n) / np.linalg.norm(np.mean(r, 0)))
            h0 = math.sqrt(ref_area * K[0, 0] * K[1, 1] / max(len(start_uv), 1) * cosn) * cosn
        lo, hi = m["range_m"]
        if not (lo <= h0 <= hi):
            tried.append(dict(px=int(comp.sum()), why="%.0f mm away: out of range" % (1000 * h0)))
            continue
        # --- the outline to a part of a pixel
        band = binary_dilation(closed, iterations=2) & ~binary_erosion(closed, iterations=2)
        pts = _subpixel(L, 0.5 * lvl, band)
        if len(pts) < 40:
            tried.append(dict(px=int(comp.sum()), why="its outline is too short (%d points)" % len(pts)))
            continue
        pts = pts + [x0_, y0]
        F = _Fit(pts, K, n, e1, e2, h0, segs)
        P0 = _on_plane(start_uv, K, n, h0 - (MOUTH_Z if kind == "opening" else 0.0))
        q = np.stack([P0 @ e1, P0 @ e2], 1)
        c0 = q.mean(0)
        w_, V = np.linalg.eigh(np.cov((q - c0).T))
        yaw0 = math.atan2(V[1, 1], V[0, 1])
        if kind == "rim":                               # (the region's extents' middle: its centroid is pulled by the
            ext = [np.percentile((q - c0) @ V[:, j], [1, 99]) for j in (1, 0)]     # notch and the pocket)
            c0 = c0 + V[:, 1] * ext[0].mean() + V[:, 0] * ext[1].mean()
        hyps = []
        for yaw in (yaw0, yaw0 + math.pi):
            cs = [c0]
            if kind == "rim":
                u = np.array([-math.sin(yaw), math.cos(yaw)])
                cs += [c0 + 0.003 * u, c0 - 0.003 * u]
            for c in cs:
                x, k, rms = F.run([c[0], c[1], yaw, 0.0])
                hyps.append((F.cost(x), x, k, rms))
        hyps = [t for t in hyps if np.all(np.isfinite(t[1])) and math.isfinite(t[3])]
        if not hyps:
            tried.append(dict(px=int(comp.sum()), why="the fit did not converge"))
            continue
        hyps.sort(key=lambda t: t[0])
        cost, x, k, rms = hyps[0]
        known = len(hyps) > 1 and hyps[1][0] > 1.5 * cost
        # --- the scale free: the size's height, the size gate
        xs, ks, _ = F.run(x, free_scale=True, gates=(0.002, 0.002))
        scale = math.exp(xs[3])
        h_s = h0 / scale
        if math.isfinite(h_d):
            if abs(h_s - h_d) > float(m["height_tol_mm"]) / 1000 or abs(scale - 1) > float(m["scale_tol"]):
                why = ("the outline is %.0f %% of the CAD's at the depth's %.0f mm (the size says %.0f mm; at most %.0f %%"
                       ", %.0f mm apart): not this part's shape and size" % (100 * scale, 1000 * h_d, 1000 * h_s,
                                                                           100 * float(m["scale_tol"]),
                                                                           float(m["height_tol_mm"])))
            h, src = h_d, "depth"
        else:
            h, src = h_s, "size"
            F.set_height(h)
            x2, k2, rms2 = F.run(x)
            if math.isfinite(rms2):
                x, k, rms = x2, k2, rms2
        if kind == "rim":                               # (the notch says which way round: +y is its side)
            fp, fm = _notch(F, x, closed, x0_, y0, K)
            known = abs(fp - fm) > 0.4
            if known and fp > fm:
                xf = x + np.array([0.0, 0.0, math.pi, 0.0])
                x, k, rms = F.run(xf, gates=(0.002, 0.002))
        sup = F.support(x, k)
        sup_g = F.support(x, k, gated=True)
        sup_main = min(sup_g.get(f, 0.0) for f in feats)
        if why is None and rms * 1000 > float(m["max_rms_mm"]):
            why = "the outline lies %.2f mm rms off the CAD's edges (at most %.2f)" % (1000 * rms, float(m["max_rms_mm"]))
        if why is None and sup_main < float(m["min_support"]):
            f = min(feats, key=lambda f: sup_g.get(f, 0.0))
            why = "the %s is seen along %.0f %% of its weakest side (at least %.0f %%)" % (
                ("mouth", "lip's outer edge", "lip's inner edge")[f], 100 * sup_g.get(f, 0.0), 100 * float(m["min_support"]))
        # --- the whole outline in the image
        cut = 0                                         # (the part's whole outline, square corners: the mouth at
        whole = (_rect(0.0, 0.0, *MOUTH_TOP, 0.0, 0, 0.0) if kind == "opening" else   # the block's top; the lip's
                 _rect(0.0, 0.0, *LIP_OUT, LIP_EDGE_Z, 1, 0.0, notch="split"))          # outer edge)
        for p2, z, f in _segment_samples(whole):
            u, v = _to_px(F.to_cam(x, p2, z), K)[0]
            if not (0 <= u < W and 0 <= v < H) or bad_m[int(v), int(u)]:
                cut += 1
        if why is None and cut:
            why = "the %s is cut by the image's edge or a blank part of it (%d points of its outline)" % (
                "mouth" if kind == "opening" else "lip", cut)
        conf = float(max(0.0, min(1.0, sup_main)) * math.exp(-(1000 * rms / float(m["max_rms_mm"])) ** 2))
        centre = F.to_cam(x, np.zeros(2), 0.0)[0]
        c, s_ = math.cos(x[2]), math.sin(x[2])
        la = c * e1 + s_ * e2
        ref = MOUTH if kind == "opening" else LIP_OUT
        zc = MOUTH_Z if kind == "opening" else LIP_EDGE_Z
        corners = _to_px(F.to_cam(x, np.array([[ref[0] / 2, ref[1] / 2], [-ref[0] / 2, ref[1] / 2],
                                               [-ref[0] / 2, -ref[1] / 2], [ref[0] / 2, -ref[1] / 2]]), zc), K)
        res = Found(why is None, why or "", conf if why is None else 0.0, centre, la, np.cross(n, la), n.copy(), known,
                    h, src, h_d, h_s, scale, 1000 * rms, sup_main, len(order), 0.0, corners.tolist())
        tried.append(dict(px=int(comp.sum()), why=why or "found", rms_mm=round(1000 * rms, 3), scale=round(scale, 4),
                          support={int(a): round(b, 3) for a, b in sup.items()}, height_from=src,
                          depth_px=nd, centre_px=[round(float(a), 1) for a in _to_px(centre[None], K)[0]]))
        key = (res.ok, res.confidence, -rms)
        if best is None or key > best[0]:
            best = (key, res)
    if best is None:
        why = tried[0]["why"] if tried else "no blue region of the part's size (at least %d px)" % int(m["min_px"])
        f = Found(False, "no candidate: " + why)
    else:
        f = best[1]
    f.tried, f.candidates, f.time_s = tried, len(order), time.perf_counter() - t0
    return f
