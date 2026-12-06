"""Composite the Blender renders into training crops: 160x160 round utensil.tip_px (food_check.log_crops_box), the same
box the engine logs and the classifier reads.
  full   a background patch (real wrist frames' upper parts, indoor HDRIs, face-like) + the whole render (block, tines,
         food, loose pieces behind)
  paste  a REAL empty-fork training frame (its own fork and block) + only the render's food pixels (tines in front of
         the food left real), moved so the rendered tines' tips land on that frame's tines
Writes <out>/data.npz: x (N,160,160,3) uint8, y (0 empty, 1 food, 2 scrap), mode, kind; masks (N,160,160) food.
  python build_dataset.py --renders renders/main --out data/synth_v1 --real-list real_labels.json"""
import argparse, glob, io, json, os, random
import numpy as np
import cv2
from PIL import Image
import sys, types
sys.modules.setdefault("rammp_feeding", types.ModuleType("rammp_feeding"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TIP = (328.5, 340.0)
BOX = (int(TIP[0] - 80), int(TIP[1] - 110), int(TIP[0] + 80), int(TIP[1] + 50))     # 248, 230, 408, 390
MX, MY = 24, 24                                                                       # canvas margin round the box
CANVAS = (BOX[0] - MX, BOX[1] - MY, BOX[2] + MX, min(400, BOX[3] + MY))


def load_rgb(f):
    return np.asarray(Image.open(f).convert("RGB"))


def jpeg(a, q):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=int(q))
    return np.asarray(Image.open(b).convert("RGB"))


class Backgrounds:
    def __init__(self, frames, hdris, r):
        self.r = r
        self.frames = [load_rgb(f) for f in frames]
        self.hdr = []
        for f in hdris:
            h = cv2.imread(f, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
            if h is None:
                continue
            h = cv2.cvtColor(h, cv2.COLOR_BGR2RGB)
            h = h / (np.percentile(h, 90) + 1e-6) * 0.7
            self.hdr.append((np.clip(h, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8))

    def face(self, w, h):
        r = self.r
        hue = r.uniform(5, 28)
        sat = r.uniform(0.18, 0.6)
        val = r.uniform(0.25, 0.95)
        base = cv2.cvtColor(np.uint8([[[hue / 2, sat * 255, val * 255]]]), cv2.COLOR_HSV2RGB)[0, 0].astype(float)
        yy, xx = np.mgrid[0:h, 0:w]
        g = 1 + r.uniform(-0.35, 0.35) * (xx / w - 0.5) + r.uniform(-0.35, 0.35) * (yy / h - 0.5)
        img = base[None, None] * g[..., None]
        for _ in range(r.randint(1, 5)):                 # nostrils, eyes, an open mouth, shadows
            c = (r.uniform(0, w), r.uniform(0, h)); ax = (r.uniform(5, w / 3), r.uniform(4, h / 4))
            col = np.array([r.uniform(10, 90), r.uniform(5, 50), r.uniform(5, 50)])
            m = np.zeros((h, w), np.float32)
            cv2.ellipse(m, (int(c[0]), int(c[1])), (int(ax[0]), int(ax[1])), r.uniform(0, 180), 0, 360, 1.0, -1)
            m = cv2.GaussianBlur(m, (0, 0), r.uniform(1, 6))[..., None]
            img = img * (1 - m) + col * m
        if r.random() < 0.5:                             # hair or a dark room past the face
            m = np.zeros((h, w), np.float32)
            pts = np.array([[r.uniform(0, w), r.uniform(0, h)] for _ in range(5)], np.int32)
            cv2.fillPoly(m, [cv2.convexHull(pts)], 1.0)
            m = cv2.GaussianBlur(m, (0, 0), 3)[..., None]
            img = img * (1 - m) + r.uniform(5, 50) * m
        img += np.random.default_rng(r.randrange(1 << 30)).normal(0, r.uniform(1, 6), img.shape)
        return np.clip(cv2.GaussianBlur(img, (0, 0), r.uniform(0.5, 3)), 0, 255).astype(np.uint8)

    def patch(self, w, h):
        r = self.r
        x = r.random()
        if x < 0.5 and self.frames:
            f = r.choice(self.frames)
            top = f[:240]                                # above the fork in every wrist frame
            s = r.uniform(0.6, 1.4)
            cw, ch = min(top.shape[1], int(w * s)), min(top.shape[0], int(h * s))
            x0, y0 = r.randint(0, top.shape[1] - cw), r.randint(0, top.shape[0] - ch)
            p = top[y0:y0 + ch, x0:x0 + cw]
        elif x < 0.8 and self.hdr:
            f = r.choice(self.hdr)
            s = r.uniform(0.3, 1.0)
            cw, ch = int(w * s * 1.5), int(h * s * 1.5)
            x0, y0 = r.randint(0, f.shape[1] - cw), r.randint(f.shape[0] // 5, f.shape[0] * 4 // 5 - ch)
            p = f[y0:y0 + ch, x0:x0 + cw]
        else:
            return self.face(w, h)
        p = cv2.resize(p, (w, h), interpolation=cv2.INTER_AREA)
        if r.random() < 0.5:
            p = p[:, ::-1]
        if r.random() < 0.3:
            p = p[::-1]
        if r.random() < 0.5:
            p = cv2.GaussianBlur(p, (0, 0), r.uniform(0.5, 3))
        return np.ascontiguousarray(p)


class Faces:
    """Face backplates as the wrist camera sees them at the delivery look: a face upside down (the camera on the
    wrist looks back at the user), 0.36-0.56 m out (FFHQ-aligned 256 px faces: eyes ~67 px apart at 0.37 m, so
    scale 0.65-1.05), the mouth, nose or chin just behind the tines, a little defocus. (a) a face filling the crop,
    (b) a face partly in frame beside clothing, a headrest or the room, (c) no face: the room (Backgrounds)."""
    def __init__(self, files, r):
        self.r = r
        self.imgs = [load_rgb(f) for f in files]

    def face(self, w, h, tip_xy, partial=False, bgs=None):
        r = self.r
        f = r.choice(self.imgs)
        if f.shape[0] != 256:
            f = cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA)
        f = f[::-1, ::-1]                                  # upside down
        if r.random() < 0.5:
            f = f[:, ::-1]
        sc = r.uniform(0.85, 1.5)
        fs = cv2.resize(np.ascontiguousarray(f), (int(256 * sc), int(256 * sc)), interpolation=cv2.INTER_AREA)
        # a point of the (rotated) face to put behind the tines: mouth, nose, chin, upper lip, cheek
        px, py = r.choice([(0.5, 0.27), (0.5, 0.42), (0.5, 0.12), (0.5, 0.33), (0.35, 0.35), (0.65, 0.35)])
        px, py = (px + r.uniform(-0.08, 0.08)) * fs.shape[1], (py + r.uniform(-0.06, 0.06)) * fs.shape[0]
        ox, oy = tip_xy[0] - px, tip_xy[1] - 20 - py
        if partial:                                        # the face pushed off to one side
            ox += r.choice([-1, 1]) * r.uniform(0.35, 0.6) * fs.shape[1]
            oy += r.uniform(-0.3, 0.3) * fs.shape[0]
        if bgs is not None and partial and r.random() < 0.5:
            canvas = bgs.patch(w, h).astype(np.float32)
        else:                                              # clothing, a headrest, a dark room behind
            col = r.choice([(20, 25, 40), (30, 45, 90), (15, 15, 18), (60, 60, 65), (40, 30, 25)])
            canvas = np.ones((h, w, 3), np.float32) * np.array(col) * r.uniform(0.6, 1.4)
        M = np.float32([[1, 0, ox], [0, 1, oy]])
        fw = cv2.warpAffine(fs.astype(np.float32), M, (w, h))
        fm = cv2.warpAffine(np.ones(fs.shape[:2], np.float32), M, (w, h))
        # the face's own edge: a soft ellipse, so the photo's background does not show as a square
        el = np.zeros(fs.shape[:2], np.float32)
        cv2.ellipse(el, (fs.shape[1] // 2, fs.shape[0] // 2), (int(fs.shape[1] * 0.5), int(fs.shape[0] * 0.56)), 0, 0, 360, 1.0, -1)
        el = cv2.GaussianBlur(el, (0, 0), 10)
        fm = fm * cv2.warpAffine(el, M, (w, h))
        out = canvas * (1 - fm[..., None]) + fw * fm[..., None]
        out = out * r.uniform(0.6, 1.25) * np.array([r.uniform(0.9, 1.1) for _ in range(3)])
        out = cv2.GaussianBlur(np.clip(out, 0, 255), (0, 0), r.uniform(0.3, 1.6))
        return out.astype(np.uint8)


def mouth_blob(img, tip_xy, r):
    """Lips, teeth or a tongue right behind the tips (pink/red/dark, cube-sized): a hard case for an EMPTY fork."""
    m = np.zeros(img.shape[:2], np.float32)
    c = (int(tip_xy[0] + r.uniform(-25, 25)), int(tip_xy[1] - r.uniform(5, 35)))
    ax = (int(r.uniform(14, 32)), int(r.uniform(8, 22)))
    cv2.ellipse(m, c, ax, r.uniform(-30, 30), 0, 360, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), r.uniform(1, 3))[..., None]
    col = np.array(r.choice([(0.75, 0.35, 0.38), (0.6, 0.2, 0.25), (0.25, 0.08, 0.1), (0.9, 0.85, 0.8), (0.8, 0.45, 0.45)]))
    col = col * r.uniform(0.7, 1.2)
    out = img * (1 - m) + col * m
    if r.random() < 0.4:                                   # teeth along one edge
        t = np.zeros(img.shape[:2], np.float32)
        cv2.ellipse(t, c, (ax[0], max(2, ax[1] // 3)), 0, 180, 360, 1.0, -1)
        t = cv2.GaussianBlur(t, (0, 0), 1)[..., None] * m
        out = out * (1 - t) + np.array([0.92, 0.9, 0.85]) * t
    return np.clip(out, 0, 1)


def render_layers(d, i):
    rg = np.asarray(Image.open(os.path.join(d, "rgba_%04d.png" % i))).astype(np.float32) / 255
    food = np.asarray(Image.open(os.path.join(d, "food_%04d.png" % i)).convert("L")).astype(np.float32) / 255
    tine = np.asarray(Image.open(os.path.join(d, "tine_%04d.png" % i)).convert("L")).astype(np.float32) / 255
    meta = json.load(open(os.path.join(d, "meta_%04d.json" % i)))
    return rg, food, tine, meta


def over(bg, rgb, a):
    return rgb * a[..., None] + bg * (1 - a[..., None])


def finish(img, r):
    """The camera's look: render softness, white balance, noise, JPEG. img float 0-1 (canvas)."""
    img = img * np.array([r.uniform(0.92, 1.08) for _ in range(3)]) * r.uniform(0.8, 1.2)
    img = np.clip(img, 0, 1) ** r.uniform(0.85, 1.15)
    if r.random() < 0.6:
        img = cv2.GaussianBlur(img, (0, 0), r.uniform(0.3, 1.1))
    img = img + np.random.default_rng(r.randrange(1 << 30)).normal(0, r.uniform(0, 0.012), img.shape)
    out = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    return jpeg(out, r.uniform(60, 95))


def crop(canvas):
    x0, y0 = BOX[0] - CANVAS[0], BOX[1] - CANVAS[1]
    return canvas[y0:y0 + 160, x0:x0 + 160]


def tine_region(frame, tuv):
    """The real fork's own pixels to keep when the background behind it is swapped: the tines (tine_mask, else a
    box round the measured tips) grown 2 px, and the block's rows (dark, from 8 px under the tips down)."""
    import food_check_ref as fc
    m = None
    try:
        tm = fc.tine_mask(frame, (tuv[0], tuv[1] - 4), 25.0, 120, 14)
        if tm is not None:
            m = tm[0].copy()
            block = tm[2]
    except Exception:
        m = None
    if m is None:
        return None
    t = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    t[block:] = 0.0
    m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    m[block:] = 1.0
    return cv2.GaussianBlur(m, (0, 0), 0.8), cv2.GaussianBlur(t, (0, 0), 0.6)


def distractors(img, x0, x1, ymax, r):
    """1-3 flat, straight-edged, light shapes (a softbox, a box, paper, a plate's edge) in the background, kept clear
    of the tines (below ymax nothing): both labels, so a cube-like shape behind the fork is not food on it."""
    h = img.shape[0]
    ymax = int(min(ymax, h))
    if ymax < 20:
        return img
    for _ in range(r.randint(1, 3)):
        cx, cy = r.uniform(x0, x1), r.uniform(0, ymax)
        rad = r.uniform(10, 45)
        n = r.choice([3, 4, 4, 5])
        ang = sorted(r.uniform(0, 2 * np.pi) for _ in range(n))
        pts = np.array([[cx + rad * r.uniform(0.6, 1.3) * np.cos(t), min(ymax - 1, cy + rad * r.uniform(0.6, 1.3) * np.sin(t))]
                        for t in ang], np.int32)
        m = np.zeros(img.shape[:2], np.float32)
        cv2.fillPoly(m, [pts], 1.0)
        m = cv2.GaussianBlur(m, (0, 0), r.uniform(0.5, 1.5))[..., None]
        base = r.choice([(0.75, 0.75, 0.75), (0.85, 0.8, 0.7), (0.9, 0.75, 0.55), (0.95, 0.93, 0.9), (0.5, 0.5, 0.52),
                         (0.85, 0.6, 0.4)])
        g = np.linspace(r.uniform(0.7, 1.0), r.uniform(0.7, 1.1), img.shape[1])[None, :, None]
        col = np.clip(np.array(base) * r.uniform(0.6, 1.15) * g, 0, 1)
        img = img * (1 - m) + col * m
    return img


def glare(img, tuv, r):
    """A specular streak on one or two tines (real tines catch the light at some poses): both labels."""
    h = np.zeros(img.shape[:2], np.float32)
    for _ in range(r.randint(1, 2)):
        k = r.randrange(4)
        u = tuv[0] + (k - 1.5) * 12.4 + r.uniform(-2, 2)
        cv2.line(h, (int(u), int(tuv[1] + r.uniform(0, 4))), (int(u + r.uniform(-2, 2)), int(tuv[1] + r.uniform(8, 15))),
                 1.0, r.randint(1, 3))
    h = cv2.GaussianBlur(h, (0, 0), 1.0)[..., None] * r.uniform(0.4, 0.9)
    return np.clip(img + h, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--renders", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--real-list", required=True)
    ap.add_argument("--hdri", default=os.path.expanduser("~/forkfood-nn/hdri"))
    ap.add_argument("--paste-frac", type=float, default=0.85)
    ap.add_argument("--faces", default=os.path.expanduser("~/forkfood-nn/faces"))
    ap.add_argument("--swap", type=float, default=0.65, help="paste: the real fork moved onto another background")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    r = random.Random(a.seed)
    L = json.load(open(a.real_list))
    bgs = Backgrounds(L["background"], sorted(glob.glob(os.path.join(a.hdri, "*.hdr"))), r)
    ff = sorted(glob.glob(os.path.join(a.faces, "ffhq", "*.png")))[:2500] + sorted(glob.glob(os.path.join(a.faces, "human_face_*.png"))) * 20
    faces = Faces(ff, r)
    print("faces", len(faces.imgs), flush=True)

    def delivery_bg(w, h, tip_xy):
        x = r.random()
        if x < 0.62:
            return faces.face(w, h, tip_xy), "a"
        if x < 0.84:
            return faces.face(w, h, tip_xy, partial=True, bgs=bgs), "b"
        return bgs.patch(w, h), "c"
    pastes = []
    for e in L["train_empty"]:
        if not e.get("tine_uv"):
            continue
        f = load_rgb(e["file"])
        pastes.append((f, e["tine_uv"], tine_region(f, e["tine_uv"])))
    print("paste frames", len(pastes), "with a tine region", sum(p[2] is not None for p in pastes), flush=True)
    metas = sorted(glob.glob(os.path.join(a.renders, "**", "meta_*.json"), recursive=True))
    if a.limit:
        metas = metas[:a.limit]
    X, Y, MODE, KIND, MASK, BGC = [], [], [], [], [], []
    cx0, cy0, cx1, cy1 = CANVAS
    dropped = dict(loose_near=0, scrap_hidden=0)
    for k, mf in enumerate(metas):
        d = os.path.dirname(mf)
        i = int(os.path.basename(mf)[5:9])
        rg, food, tine, meta = render_layers(d, i)
        y = {"empty": 0, "food": 1, "scrap": 2}[meta["label"]]
        if y == 0 and any(abs(u - meta["tip_uv"][0]) < 40 and v > meta["tip_uv"][1] - 45 for u, v, _ in meta.get("loose", [])):
            dropped["loose_near"] += 1
            continue
        gain = r.uniform(0.55, 1.3)
        rgb = np.clip(rg[..., :3] * gain * np.array([r.uniform(0.9, 1.1) for _ in range(3)]), 0, 1)
        alpha = rg[..., 3]
        if r.random() < 0.7:                               # soft edges on the render alone (real food is soft)
            s = r.uniform(0.4, 1.6)
            pre = cv2.GaussianBlur(rgb * alpha[..., None], (0, 0), s)
            alpha = cv2.GaussianBlur(alpha, (0, 0), s)
            rgb = np.where(alpha[..., None] > 1e-3, pre / np.maximum(alpha[..., None], 1e-3), 0)
            food = cv2.GaussianBlur(food, (0, 0), s)
        hard = None
        if pastes and r.random() < a.paste_frac:
            swap = r.random() < a.swap
            frame, tuv, treg = r.choice([p for p in pastes if p[2] is not None] if swap else pastes)
            bg = frame.astype(np.float32) / 255
            bgc = "none"
            if swap and treg is not None:                  # the real fork over a face, a person, a room
                pb = np.zeros_like(bg)
                p_, bgc = delivery_bg(cx1 - cx0, cy1 - cy0, (tuv[0] - cx0, tuv[1] - cy0))
                pb[cy0:cy1, cx0:cx1] = p_.astype(np.float32) / 255
                keep = treg[0][..., None]
                bg = np.where(np.arange(400)[:, None, None] < cy0, bg, bg * keep + pb * (1 - keep))
            if treg is not None and r.random() < 0.5:      # the tines lit differently (bright against a bright room)
                tm = treg[1][..., None]
                lit = np.clip(bg * r.uniform(0.8, 2.0) + r.uniform(0, 0.15) + np.array([r.uniform(-0.03, 0.04) for _ in range(3)]), 0, 1)
                bg = bg * (1 - tm) + lit * tm
            if r.random() < 0.5:
                bg = np.clip(bg * r.uniform(0.75, 1.25), 0, 1)
            if r.random() < 0.3:
                bg = distractors(bg, cx0, cx1, tuv[1] - 40, r)
            if bgc in ("a", "b") and r.random() < 0.3:
                keep = treg[0][..., None]                 # (lips behind the tines, the real fork kept in front)
                bg = bg * keep + mouth_blob(bg, tuv, r) * (1 - keep)
            if r.random() < 0.15:
                bg = glare(bg, tuv, r)
            du, dv = tuv[0] - meta["tip_uv"][0], tuv[1] - meta["tip_uv"][1]
            if y == 0 and food.max() == 0 and r.random() < 0.25:
                # a hard negative: a rendered piece from another sample, smaller and well past the tips (in the bowl)
                j = r.choice(metas)
                rg2, food2, _, m2 = render_layers(os.path.dirname(j), int(os.path.basename(j)[5:9]))
                if food2.max() > 0:
                    sc = r.uniform(0.5, 0.8)
                    cu, cv_ = m2["tip_uv"]
                    up = r.uniform(40, 75)
                    M2 = np.float32([[sc, 0, (1 - sc) * cu + du + r.uniform(-30, 30)], [0, sc, (1 - sc) * cv_ + dv - up]])
                    hard = (cv2.warpAffine(rg2[..., :3], M2, (640, 400)), cv2.warpAffine(food2, M2, (640, 400)))
            M = np.float32([[1, 0, du], [0, 1, dv]])
            fs = cv2.warpAffine(food, M, (640, 400))
            rs = cv2.warpAffine(rgb, M, (640, 400))
            if hard is not None:
                bg = over(bg, hard[0] * r.uniform(0.6, 1.1), hard[1])
            comp = over(bg, rs, fs)[cy0:cy1, cx0:cx1]
            fm = fs
            mode = "paste_hard" if hard is not None else "paste"
        else:
            tip_c = (meta["tip_uv"][0] - cx0, meta["tip_uv"][1] - cy0)
            p_, bgc = delivery_bg(cx1 - cx0, cy1 - cy0, tip_c) if r.random() < 0.7 else (bgs.patch(cx1 - cx0, cy1 - cy0), "c")
            bg = p_.astype(np.float32) / 255
            if r.random() < 0.3:
                bg = distractors(bg, 0, cx1 - cx0, meta["tip_uv"][1] - 40 - cy0, r)
            if bgc in ("a", "b") and r.random() < 0.3:
                bg = mouth_blob(bg, tip_c, r)
            comp = over(bg, rgb[cy0:cy1, cx0:cx1], alpha[cy0:cy1, cx0:cx1])
            fm = food
            mode = "full"
        fmc = fm[cy0:cy1, cx0:cx1] if fm.shape[0] == 400 else fm
        fcrop = crop(fmc)
        if y == 2:                                         # a scrap: food only where it is clearly seen
            if (fcrop > 0.5).sum() < 40:
                dropped["scrap_hidden"] += 1
                continue
        out = crop(finish(comp, r))
        X.append(out); Y.append(y); MODE.append(mode); KIND.append(meta.get("kind") or ""); BGC.append(bgc)
        MASK.append((fcrop * 255).astype(np.uint8))
        if k % 1000 == 0:
            print(k, len(metas), flush=True)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "data.npz"), x=np.stack(X), y=np.array(Y), mode=np.array(MODE),
                        kind=np.array(KIND), mask=np.stack(MASK), bg=np.array(BGC))
    print("wrote", len(X), np.bincount(Y), {m: MODE.count(m) for m in set(MODE)}, dropped,
          "backgrounds", {b: BGC.count(b) for b in sorted(set(BGC))})


if __name__ == "__main__":
    main()
