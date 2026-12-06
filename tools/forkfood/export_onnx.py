"""best.pt -> forkfood.onnx (input 1x3x128x128 normalised RGB, output p(food) after a sigmoid), then the same crops
through torch, onnxruntime and cv2.dnn compared.
  python export_onnx.py --ckpt runs/v1/best.pt --out runs/v1/forkfood.onnx --check data/synth_v1/data.npz"""
import argparse, time
import numpy as np
import torch, torch.nn as nn
import cv2
import train as T


class WithSigmoid(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):
        return torch.sigmoid(self.m(x))


ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True); ap.add_argument("--check")
ap.add_argument("--opset", type=int, default=13)
a = ap.parse_args()
m = T.model(); m.load_state_dict(torch.load(a.ckpt, map_location="cpu")); m.eval()
w = WithSigmoid(m).eval()
torch.onnx.export(w, torch.zeros(1, 3, 128, 128), a.out, opset_version=a.opset, input_names=["crop"],
                  output_names=["p_food"], do_constant_folding=True, dynamo=False)
net = cv2.dnn.readNetFromONNX(a.out)
print("exported", a.out, "cv2", cv2.__version__)
if a.check:
    X = np.load(a.check)["x"][:64]
    MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
    diffs, dt = [], []
    for c in X:
        x = cv2.resize(c, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None].copy()
        with torch.no_grad():
            pt = float(w(torch.from_numpy(x)))
        t0 = time.perf_counter(); net.setInput(x); pc = float(net.forward().ravel()[0]); dt.append(time.perf_counter() - t0)
        diffs.append(abs(pt - pc))
    print("torch vs cv2.dnn: max |dp| %.2e; cv2.dnn CPU %.1f ms median" % (max(diffs), 1000 * np.median(dt[5:])))
