"""The force switches' ROS interface against the real arm driver (kinova-gen3-ros2 --sim, tests/test_ros.sh): /ee_state
read fresh and zeroed, the contact thresholds switched to sensitive and back (/set_contact_thresholds, with the token),
a move watched by the force guard through Arm.run's check, and the compliant hold -- an impedance goal at the arm's own
joints that ends with the arm held, then position control where it is. (The sim arm has no dynamics: its /ee_state
wrench is zero under position control, so nothing here touches anything.) Run inside the module's image."""

from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("RAMMP_NO_LOCAL", "1")
os.environ.setdefault("RAMMP_STATE_DIR", "/tmp/rammp_state")
os.environ.setdefault("RAMMP_SET", "deployment.runs_dir=/tmp/rammp_runs,planner.world_file=/tmp/rammp_state/world.yaml,"
                                   "planner.world_file_in_planner=")

import numpy as np  # noqa: E402

from rammp_feeding import force  # noqa: E402
from rammp_feeding.arm import Arm, Held  # noqa: E402
from rammp_feeding.config import cfg  # noqa: E402
from rammp_feeding.ros import Robot  # noqa: E402


class Tool(Held):
    """Something held with its tip at the tool frame, no camera (the wiring has none to calibrate)."""
    camera = False
    name = "the tool"


def main() -> int:
    r = Robot("rammp_wiring_force")
    r.robot_description(wait_s=10)
    r.joint_sample(wait_s=10)
    t, w = r.ee_wrench(float(cfg.force.max_age_s), wait_s=10)
    print("/ee_state: wrench", np.round(w, 3), "%.0f ms old" % (1000 * (time.time() - t)))
    assert np.all(np.isfinite(w))
    z = force.zero(r, "wiring")
    print("zero:", np.round(z, 3))
    prof, th = r.set_contact_profile("sensitive")
    print("contact thresholds: sensitive ->", prof, th)
    assert prof == 1 and th == [8.0, 8.0, 6.0, 6.0, 2.0, 2.0, 2.0], (prof, th)
    prof, th = r.set_contact_profile("default", cancellable=False)
    print("contact thresholds: default ->", prof, th)
    assert prof == 0 and th == [16.0, 16.0, 12.0, 12.0, 4.0, 4.0, 4.0], (prof, th)
    arm = Arm(r, held=Tool())
    q = arm.q()
    path = [q, list(np.asarray(q) + [0, 0, 0, 0, 0, 0, 0.3])]
    g = force.ForceGuard(r, "wiring move", limit_n=float(cfg.delivery.approach_n)).start()
    arm.run(path, "wiring move", dps=5.0, check=g)
    print("a move watched by the force guard: %d readings, none over %.1f N" % (len(g.trace), g.limit_n))
    assert g.hit is None and g.trace
    h = force.Hold.start(arm, "wiring hold")
    time.sleep(1.0)                                    # (held after the goal ended)
    print("the hold: %.1f mm from where it began" % (1000 * h.displacement()))
    assert h.check() is None
    h.end()
    print("ROS FORCE WIRING OK")
    r.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
