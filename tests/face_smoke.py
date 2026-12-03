"""MediaPipe in the image: the face landmarker built the way rammp_feeding.face builds it (the model the image ships),
run on a blank frame (no face: None, no error) and on the repo's two face photos, as they are and padded to 512 x 640
(the camera's frames are not square). Run inside the image, with sim/assets/cad mounted at /faces:
  docker run --rm -v "$PWD/sim/assets/cad:/faces:ro" -v "$PWD/tests:/tests:ro" IMG python3 /tests/face_smoke.py"""
import cv2
import mediapipe
import numpy as np

from rammp_feeding.face import Face

print("mediapipe", mediapipe.__version__)
face = Face()
assert face.landmarks(np.zeros((480, 640, 3), np.uint8)) is None, "a face found in a blank frame"


def photo(name, pad):
    rgb = cv2.cvtColor(cv2.imread(f"/faces/{name}.png"), cv2.COLOR_BGR2RGB)
    if pad:
        rgb = cv2.copyMakeBorder(rgb, 0, 0, 64, 64, cv2.BORDER_REPLICATE)     # 512 x 512 -> 512 x 640
    return rgb


def opening(L):
    return float(np.linalg.norm(L[13] - L[14]) / np.linalg.norm(L[61] - L[291]))


for pad in (False, True):
    L = {n: face.landmarks(photo(n, pad)) for n in ("human_face_open", "human_face_closed")}
    for n, v in L.items():
        assert v is not None and v.shape[0] >= 468, f"{n} (padded={pad}): no face landmarks"
    o, c = opening(L["human_face_open"]), opening(L["human_face_closed"])
    print(f"padded={pad}: {L['human_face_open'].shape[0]} landmarks, mouth open {o:.2f}, closed {c:.2f}")
    assert o > c, "the open mouth does not read more open than the closed one"
print("FACE OK")
