"""Wrist colour frames out of a ROS 2 bag (rosbags, no ROS): every --every-th frame as JPEG plus index.json with the
time and the nearest joint state. Frames stay on this machine (faces).
  python extract_bag.py BAG_DIR OUT_DIR [--every 5]"""
import argparse, json, os
import numpy as np
from PIL import Image
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("bag"); ap.add_argument("out"); ap.add_argument("--every", type=int, default=5)
ap.add_argument("--topic", default="/wrist_camera/color/image_raw")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
ts = get_typestore(Stores.ROS2_HUMBLE)
with AnyReader([Path(a.bag)], default_typestore=ts) as r:
    print({c.topic: (c.msgtype, c.msgcount) for c in r.connections})
    jc = [c for c in r.connections if c.topic == "/joint_states"]
    joints = []
    for c, t, raw in r.messages(connections=jc):
        m = r.deserialize(raw, c.msgtype)
        joints.append((t, list(m.name), [float(v) for v in m.position]))
    jt = np.array([j[0] for j in joints]) if joints else np.zeros(0)
    cc = [c for c in r.connections if c.topic in (a.topic, a.topic + "/compressed")]
    idx, n = [], 0
    for c, t, raw in r.messages(connections=cc):
        n += 1
        if (n - 1) % a.every:
            continue
        m = r.deserialize(raw, c.msgtype)
        if c.msgtype.endswith("CompressedImage"):
            import io
            img = Image.open(io.BytesIO(bytes(m.data))).convert("RGB")
        else:
            d = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
            if m.encoding.lower().startswith("bgr"):
                d = d[..., ::-1]
            img = Image.fromarray(np.ascontiguousarray(d[..., :3]))
        name = "%05d.jpg" % len(idx)
        img.save(os.path.join(a.out, name), quality=92)
        q = None
        if len(jt):
            k = int(np.argmin(np.abs(jt - t)))
            q = dict(zip(joints[k][1], joints[k][2]))
        idx.append(dict(file=name, t=t / 1e9, q=q))
    json.dump(idx, open(os.path.join(a.out, "index.json"), "w"))
    print("frames", n, "saved", len(idx))
