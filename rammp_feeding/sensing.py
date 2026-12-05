"""What the robot senses, one function each, real or fake (fakes.py, chosen in config: fakes.*). Every caller goes
through here, so a stand-in replaces the real sensing everywhere at once:

    from rammp_feeding import sensing
    target = sensing.now().target(robot, arm, out)

  target(robot, arm, out)              the piece to pick, from food_detect_start (perception.perceive)
  under(robot, arm, out, name)         what is under the utensil tip (acquire.measure's reading)
  face(arm)                            the user's face: orient, find, wait_open, mouth (face.Face)
  bite(robot, arm, timeout_s, settle)  the bite at the mouth: 0, or 4 none (deliver.bite)
  opening(robot, arm, out)             the fork's opening on its stand (fork.find)
  strip(robot, arm, out, toward, like) the stand's strip (fork.strip)
  fork_px(robot)                       the fork in the fingers, in the wrist image (fork.fork_px)
  rim(robot, arm, out, like)           the empty top holder's blue lip (fork.rim; utensil.pick.back_look)

use(Sensing(...)) puts any set of them in place (the tests' own); use(None) goes back to the config's choice.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable

from rammp_feeding import fakes


@dataclass
class Sensing:
    target: Callable
    under: Callable
    face: Callable
    bite: Callable
    opening: Callable
    strip: Callable
    fork_px: Callable
    rim: Callable | None = None                         # (None: fork.rim)


_FACE: dict = {}
_FACE_LOCK = threading.Lock()
_USE: dict = {"sensing": None}
log = logging.getLogger("rammp")


def _real_face(arm):
    """MediaPipe's landmarker, loaded once (about a second) and kept; a caller while warm_face loads it waits for it."""
    with _FACE_LOCK:
        if "face" not in _FACE:
            from rammp_feeding.face import Face
            _FACE["face"] = Face()
        return _FACE["face"]


def warm_face() -> threading.Thread | None:
    """node.warm_face (on): the real face landmarker (MediaPipe's import and model, 1.5-2.5 s on Snorlax: most of the
    first bite's 3.5 s between the scoop and the swing, 0.9 s on later bites) loaded on a thread at the meal's start,
    while the arm picks the fork; nothing else changes (the same Face, the first delivery waits on it if still loading).
    None when off, already loaded, or the face is a fake. A failure is logged and left to the delivery, as before."""
    from rammp_feeding.config import cfg
    if not bool(cfg.get("node.warm_face", True)) or now().face is not _real_face or "face" in _FACE:
        return None

    def load():
        try:
            t0 = time.time()
            _real_face(None)
            log.info("  the face landmarker loaded ahead of the first bite (%.1f s, node.warm_face)", time.time() - t0)
        except Exception as e:  # noqa: BLE001          (the delivery loads it again and says why)
            log.warning("  the face landmarker did not load ahead of the first bite: %s", e)
    t = threading.Thread(target=load, name="warm_face", daemon=True)
    t.start()
    return t


def _real_under(robot, arm, out, name):
    from rammp_feeding import record
    from rammp_feeding.arm import MoveError
    from rammp_feeding.config import cfg
    from rammp_feeding.perception import under_tip
    D = robot.cameras["camera"].depth_median(int(cfg.perception.depth_frames), time.time(),
                                             wait_s=float(cfg.perception.depth_wait_s))
    record.save_npy(out, "depth_%s.npy" % name, D)
    try:
        return under_tip(D, arm)
    except ValueError as e:
        raise MoveError(str(e))


def configured() -> Sensing:
    """The config's choice: each fake where fakes.<kind> is set, the real sensing otherwise."""
    from rammp_feeding import deliver, fork, perception
    food, mouth, holder = fakes.on("food"), fakes.on("mouth"), fakes.on("holder")
    return Sensing(
        target=fakes.perceive if food else perception.perceive,
        under=(lambda robot, arm, out, name: fakes.under_tip(arm)) if food else _real_under,
        face=fakes.Face if mouth else _real_face,
        bite=fakes.bite if mouth else deliver.bite,
        opening=fakes.find if holder else fork.find,
        strip=fakes.strip if holder else fork.strip,
        fork_px=fakes.fork_px if holder else fork.fork_px,
        rim=fakes.rim if holder else fork.rim)


def now() -> Sensing:
    return _USE["sensing"] or configured()


def use(s: Sensing | None) -> None:
    _USE["sensing"] = s
