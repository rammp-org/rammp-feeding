"""Food on the fork: MobileNetV3-small (ImageNet weights), one logit, on 160x160 crops round utensil.tip_px resized to
128. Train on the synthetic set, select on its held-out synthetic split, then score the REAL test crops (never used
for training or selection).
  python train.py --data data/synth_v1/data.npz --real real_labels.json --out runs/v1"""
import argparse, json, os, random, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as Fn
import torchvision
from PIL import Image

IN = 128
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
BOX = (248, 230, 408, 390)


def model():
    m = torchvision.models.mobilenet_v3_small(weights=torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, 1)
    return m


def prep(x):
    """uint8 (N,160,160,3) -> normalised float (N,3,128,128)."""
    t = x.permute(0, 3, 1, 2).float() / 255
    t = Fn.interpolate(t, size=(IN, IN), mode="bilinear", align_corners=False, antialias=True)
    return (t - MEAN.to(t.device)) / STD.to(t.device)


def augment(x):
    """x float (N,3,160,160) in 0-1 on the GPU: shift/scale/rotate (the grip moves), colour, blur, noise."""
    N = x.shape[0]
    dev = x.device
    ang = (torch.rand(N, device=dev) - 0.5) * 2 * np.radians(5)
    sc = 1 + (torch.rand(N, device=dev) - 0.5) * 0.2
    tx = (torch.rand(N, device=dev) - 0.5) * 2 * (10 / 80)
    ty = (torch.rand(N, device=dev) - 0.5) * 2 * (8 / 80)
    A = torch.zeros(N, 2, 3, device=dev)
    A[:, 0, 0] = torch.cos(ang) / sc; A[:, 0, 1] = -torch.sin(ang) / sc; A[:, 0, 2] = tx
    A[:, 1, 0] = torch.sin(ang) / sc; A[:, 1, 1] = torch.cos(ang) / sc; A[:, 1, 2] = ty
    g = Fn.affine_grid(A, x.shape, align_corners=False)
    x = Fn.grid_sample(x, g, padding_mode="reflection", align_corners=False)
    b = 1 + (torch.rand(N, 1, 1, 1, device=dev) - 0.5) * 0.5
    c = 1 + (torch.rand(N, 1, 1, 1, device=dev) - 0.5) * 0.5
    s = 1 + (torch.rand(N, 1, 1, 1, device=dev) - 0.5) * 0.6
    wb = 1 + (torch.rand(N, 3, 1, 1, device=dev) - 0.5) * 0.12
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * c + m
    gray = x.mean(1, keepdim=True)
    x = (x - gray) * s + gray
    x = x * b * wb
    if True:
        k = torch.rand(N, device=dev) < 0.3
        if k.any():
            x[k] = torchvision.transforms.functional.gaussian_blur(x[k], 5, 1.0)
    x = x + torch.randn_like(x) * (torch.rand(N, 1, 1, 1, device=dev) * 0.02)
    x = x.clamp(0, 1)
    flip = torch.rand(N, device=dev) < 0.5                    # the fork is symmetric left-right
    x[flip] = x[flip].flip(3)
    return x


def to_in(x01):
    t = Fn.interpolate(x01, size=(IN, IN), mode="bilinear", align_corners=False, antialias=True)
    return (t - MEAN.to(t.device)) / STD.to(t.device)


def load_crop(f):
    """A full 640x400 wrist frame (the box cut out) or a logged 160x160 crop (food_check.log_crops) as it is."""
    im = np.asarray(Image.open(f).convert("RGB"))
    return im if im.shape[:2] == (160, 160) else im[BOX[1]:BOX[3], BOX[0]:BOX[2]]


def logged(path, only_confirmed=False):
    """tools/forkfood/fork_crops_labels.py's output: (train entries, test entries) with label empty/food."""
    tr, te = [], []
    for c in json.load(open(path)):
        if c["label"] not in ("empty", "food") or (only_confirmed and c["label"] == "food" and not c["confirmed"]):
            continue
        e = dict(file=c["file"], idx=c["meal"] + "/" + os.path.basename(c["file"]), label=c["label"], pose=c["pose"])
        if c["pose"] == "delivery":
            e["bg"] = "face" if c.get("face") else "noface"   # (the engine saw a face in that delivery, or not)
        (te if c["split"] == "test" else tr).append(e)
    return tr, te


def real_crops(L):
    X, meta = [], []
    for e in L["test"]:
        X.append(load_crop(e["file"]))
        meta.append(e)
    return np.stack(X), meta


@torch.no_grad()
def scores(m, X, dev, bs=256):
    m.eval()
    out = []
    for i in range(0, len(X), bs):
        t = torch.from_numpy(X[i:i + bs]).to(dev)
        out.append(torch.sigmoid(m(prep(t))).squeeze(1).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--real", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crops-labels", nargs="*", default=[], help="fork_crops_labels.py outputs (logged meals)")
    ap.add_argument("--real-repeat", type=int, default=4, help="the real training crops (train-side bags) repeated")
    a = ap.parse_args()
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    xs, ys = [], []
    bgs = []
    for f in a.data:
        d = np.load(f)
        xs.append(d["x"]); ys.append(d["y"])
        bgs.append(d["bg"] if "bg" in d.files else np.array(["?"] * len(d["y"])))
    B = np.concatenate(bgs)
    audit = {}
    for b in sorted(set(B)):
        audit[str(b)] = dict(n=int((B == b).sum()), empty=int(((B == b) & (np.concatenate(ys) == 0)).sum()))
    print("training backgrounds", audit, flush=True)
    X = np.concatenate(xs); Y = np.concatenate(ys)
    T = np.where(Y == 0, 0.0, np.where(Y == 1, 1.0, 0.8)).astype(np.float32)   # a scrap: food, softer
    n = len(X)
    perm = np.random.permutation(n)
    nv = int(n * a.val_frac)
    vi, ti = perm[:nv], perm[nv:]
    L0 = json.load(open(a.real))
    for cl in a.crops_labels:
        tr, te = logged(cl)
        L0.setdefault("real_train", []).extend(tr)
        L0["test"].extend(te)
    if L0.get("real_train") and a.real_repeat:
        rx = np.stack([load_crop(e["file"]) for e in L0["real_train"]])
        ry = np.array([{"empty": 0, "food": 1}[e["label"]] for e in L0["real_train"]])
        k0 = len(X)
        X = np.concatenate([X, rx]); Y = np.concatenate([Y, ry]); T = np.concatenate([T, ry.astype(np.float32)])
        ti = np.concatenate([ti] + [np.arange(k0, len(X))] * a.real_repeat)
        print("real training crops", len(rx), "x", a.real_repeat, "food", int(ry.sum()), flush=True)
    dev = "cuda"
    m = model().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(ti) // a.bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
    Xg = torch.from_numpy(X)                                     # (pinned on the CPU; batches moved)
    Tg = torch.from_numpy(T)
    best = (1e9, None)
    L = L0
    RX, RM = real_crops(L)
    log = []
    for ep in range(a.epochs):
        m.train()
        np.random.shuffle(ti)
        t0, tl = time.time(), 0.0
        for k in range(len(ti) // a.bs):
            idx = ti[k * a.bs:(k + 1) * a.bs]
            x = Xg[idx].to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
            x = augment(x)
            logit = m(to_in(x)).squeeze(1)
            loss = Fn.binary_cross_entropy_with_logits(logit, Tg[idx].to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            tl += loss.item()
        pv = scores(m, X[vi], dev)
        vl = float(np.mean(-(T[vi] * np.log(pv + 1e-6) + (1 - T[vi]) * np.log(1 - pv + 1e-6))))
        vacc = float(np.mean((pv > 0.5) == (Y[vi] > 0)))
        rec = dict(ep=ep, train_loss=tl / max(1, len(ti) // a.bs), val_loss=vl, val_acc=vacc, s=time.time() - t0)
        log.append(rec); print(rec, flush=True)
        if vl < best[0]:
            best = (vl, ep)
            torch.save(m.state_dict(), os.path.join(a.out, "best.pt"))
    m.load_state_dict(torch.load(os.path.join(a.out, "best.pt")))
    pv = scores(m, X[vi], dev)
    pr = scores(m, RX, dev)
    res = dict(best_epoch=best[1], val_loss=best[0], log=log, train_backgrounds=audit,
               synth_val=dict(acc=float(np.mean((pv > 0.5) == (Y[vi] > 0))),
                              p_empty=np.percentile(pv[Y[vi] == 0], [50, 95, 99]).tolist(),
                              p_food=np.percentile(pv[Y[vi] == 1], [1, 5, 50]).tolist()),
               real=[dict(file=e["file"], idx=e["idx"], label=e["label"], pose=e["pose"] + ("/" + e["bg"] if e.get("bg") else ""),
                         p=float(p)) for e, p in zip(RM, pr)])
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    summ = summary(res["real"])
    res["summary"] = summ
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    for pose, d in summ.items():
        print("REAL %-8s %s" % (pose, json.dumps(d)))


def summary(real, food_min=0.8, empty_max=0.2):
    """Per pose: counts, verdicts at the thresholds (food / empty / unsure per true label), the score ranges and the
    margin (lowest loaded p minus highest empty p; > 0: a threshold separates them)."""
    out = {}
    for pose in sorted(set(r["pose"] for r in real)):
        R = [r for r in real if r["pose"] == pose]
        d = {}
        for lab in ("empty", "food", "scrap"):
            ps = sorted(r["p"] for r in R if r["label"] == lab)
            if not ps:
                continue
            v = ["food" if p >= food_min else "empty" if p <= empty_max else "unsure" for p in ps]
            d[lab] = dict(n=len(ps), said_food=v.count("food"), said_empty=v.count("empty"), unsure=v.count("unsure"),
                          p_min=round(ps[0], 3), p_med=round(ps[len(ps) // 2], 3), p_max=round(ps[-1], 3))
        if "empty" in d and "food" in d:
            d["margin"] = round(d["food"]["p_min"] - d["empty"]["p_max"], 3)
            tot = d["empty"]["n"] + d["food"]["n"]
            d["acc_at_0.5"] = round((sum(r["p"] < 0.5 for r in R if r["label"] == "empty") +
                                     sum(r["p"] >= 0.5 for r in R if r["label"] == "food")) / tot, 3)
        out[pose] = d
    return out


if __name__ == "__main__":
    main()
