"""The realism check: real wrist crops beside composited renders at the same pose, empty and loaded (alex-style dark).
  python make_sheet.py --renders renders/main/c0 --real real_labels.json --out /tmp/forkfood_render_vs_real.png"""
import argparse, glob, json, os, random, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(__file__))
import build_dataset as B

BG, PANEL, BORDER, INK, MUTED, ACCENT = "#0e0f10", "#141516", "#2a2c2f", "#e4e1d8", "#8a877e", "#e2683c"
FD = os.path.expanduser("~/forkfood-nn/fonts/")
T = lambda s: ImageFont.truetype(FD + "RobotoCondensed-700.ttf", s)
M = lambda s: ImageFont.truetype(FD + "RobotoMono-500.ttf", s)
R = lambda s: ImageFont.truetype(FD + "Roboto-400.ttf", s)
TILE = 240


def real_crop(f):
    im = np.asarray(Image.open(f).convert("RGB"))
    return im[B.BOX[1]:B.BOX[3], B.BOX[0]:B.BOX[2]]


def render_on(frame, tuv, d, i, r, food_only=True):
    rg, food, tine, meta = B.render_layers(d, i)
    rgb = np.clip(rg[..., :3] * r.uniform(0.8, 1.1), 0, 1)
    du, dv = (tuv[0] - meta["tip_uv"][0], tuv[1] - meta["tip_uv"][1]) if tuv else (0, 0)
    import cv2
    Mx = np.float32([[1, 0, du], [0, 1, dv]])
    a = food if food_only else rg[..., 3]
    a = cv2.warpAffine(a, Mx, (640, 400)); rgb = cv2.warpAffine(rgb, Mx, (640, 400))
    comp = B.over(frame.astype(np.float32) / 255, rgb, a)
    c = comp[B.CANVAS[1]:B.CANVAS[3], B.CANVAS[0]:B.CANVAS[2]]
    return B.crop(B.finish(c, r)), meta


def full_on(bgpatch, d, i, r):
    rg, food, tine, meta = B.render_layers(d, i)
    c0 = B.CANVAS
    comp = B.over(bgpatch.astype(np.float32) / 255, rg[c0[1]:c0[3], c0[0]:c0[2], :3], rg[c0[1]:c0[3], c0[0]:c0[2], 3])
    return B.crop(B.finish(comp, r)), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--renders", required=True)
    ap.add_argument("--real", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = random.Random(3)
    L = json.load(open(a.real))
    test = {e["idx"]: e for e in L["test"]}
    metas = {}
    for mf in sorted(glob.glob(os.path.join(a.renders, "meta_*.json"))):
        m = json.load(open(mf)); metas[m["i"]] = m
    by = lambda lab, kind=None: [i for i, m in metas.items() if m["label"] == lab and (kind is None or m["kind"] == kind)]
    bgs = B.Backgrounds(L["background"], sorted(glob.glob(os.path.expanduser("~/forkfood-nn/hdri/*.hdr"))), r)
    te = [e for e in L["train_empty"] if e["tine_uv"]]
    real_bowl_empty = B.load_rgb(test[31]["file"]); deliv_empty = B.load_rgb(test[24]["file"])
    from scipy import ndimage as ndi
    rows = []
    # 1 bowl, empty
    rows.append(("BOWL LOOK, EMPTY", [("real", real_crop(test[k]["file"]), "#%d" % k) for k in (31, 40, 91)],
                 [("render", full_on(bgs.patch(*(B.CANVAS[2] - B.CANVAS[0], B.CANVAS[3] - B.CANVAS[1])), a.renders, i, r)[0],
                   "full #%d" % i) for i in by("empty")[:3]]))
    # 2 bowl, loaded: rendered food pasted on real empty frames (their own fork)
    fr = []
    for k, i in enumerate(by("food", "cheese")[:2] + by("food", "chicken")[:1]):
        e = te[k * 3 % len(te)]
        fr.append(("paste", render_on(B.load_rgb(e["file"]), e["tine_uv"], a.renders, i, r)[0],
                   "paste %s #%d" % (metas[i]["kind"], i)))
    rows.append(("BOWL LOOK, A CUBE ON", [("real", real_crop(test[k]["file"]), "#%d" % k) for k in (35, 88, 92)], fr))
    # 3 delivery, loaded
    fr = []
    for i in by("food", "cheese")[3:5] + by("food", "apple")[:1]:
        fr.append(("paste", render_on(deliv_empty, (339.0, 345.0), a.renders, i, r)[0],
                   "on real empty #24, %s #%d" % (metas[i]["kind"], i)))
    rows.append(("DELIVERY LOOK, A CUBE ON", [("real", real_crop(test[k]["file"]), "#%d" % k) for k in (29, 19, 63)], fr))
    # 4 delivery, empty
    fr = [("render", full_on(bgs.face(B.CANVAS[2] - B.CANVAS[0], B.CANVAS[3] - B.CANVAS[1]), a.renders, i, r)[0],
           "full, face-like bg #%d" % i) for i in by("empty")[3:6]]
    rows.append(("DELIVERY LOOK, EMPTY", [("real", real_crop(test[k]["file"]), "#%d" % k) for k in (24,)], fr))
    # 5 scraps
    fr = []
    for k, i in enumerate(by("scrap")[:3]):
        e = te[(k * 5 + 1) % len(te)]
        fr.append(("paste", render_on(B.load_rgb(e["file"]), e["tine_uv"], a.renders, i, r)[0], "paste scrap #%d" % i))
    rows.append(("A SCRAP LEFT ON A TINE", [("real", real_crop(test[k]["file"]), "#%d" % k) for k in (51, 101)], fr))

    W = 40 + 6 * (TILE + 8) + 40
    H = 120 + len(rows) * (TILE + 60) + 40
    S = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(S)
    d.rectangle((20, 26, 34, 40), fill=ACCENT)
    d.text((44, 18), "FORK FOOD: RENDERS BESIDE REAL WRIST CROPS", font=T(28), fill=INK)
    d.text((20, 58), "Left 3: real Snorlax wrist frames, 2026-12-05 (held-out test set). Right 3: Blender renders, "
           "composited. The 160 px box round tip_px (328.5, 340) the classifier reads.", font=R(16), fill=MUTED)
    d.text((20, 80), "full: rendered fork, block and food over a background patch.  paste: rendered food only, on a "
           "real empty-fork frame, moved onto its tines.", font=R(16), fill=MUTED)
    y = 120
    for title, real, rend in rows:
        d.text((20, y), title, font=T(20), fill=INK)
        d.text((20 + 3 * (TILE + 8) + 12, y + 4), "RENDER", font=M(14), fill=MUTED)
        d.text((20 + 2 * (TILE + 8) + TILE - 40, y + 4), "REAL", font=M(14), fill=MUTED)
        y += 28
        for j, (_, img, cap) in enumerate(real + [(None, None, None)] * (3 - len(real)) + rend):
            if j >= 6:
                break
            if img is None:
                continue
            x = 20 + j * (TILE + 8) + (12 if j >= 3 else 0)
            S.paste(Image.fromarray(img).resize((TILE, TILE), Image.LANCZOS), (x, y))
            d.rectangle((x - 1, y - 1, x + TILE, y + TILE), outline=BORDER)
            d.line((x - 1, y - 1, x + 7, y - 1), fill=ACCENT, width=2); d.line((x - 1, y - 1, x - 1, y + 7), fill=ACCENT, width=2)
            d.text((x, y + TILE + 4), cap, font=M(12), fill=MUTED)
        y += TILE + 32
    S.save(a.out)
    print(a.out, S.size)


if __name__ == "__main__":
    main()
