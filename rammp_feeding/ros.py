"""The robot, as the RAMMP stack serves it -- the only module that speaks ROS 2. Two ways to run:

  the rammp CLI   its own node, spun on its own thread, everything below subscribed for the command's life
  the node        (rammp_feeding/engine.py) one Robot per action, on the engine's node: every subscription, client and
                  publisher made in that action's scope and destroyed when it ends (close()), only the cameras the
                  action uses, and `check()` -- the action's cancel -- polled by every wait here

What it uses:

  arm       kinova-gen3-ros2 2.0: /arm/robot_description (its model, rooted at arm_mount), /joint_states
            (arm_joint_1..7: joints, torques), /control_status (the e-stop, arbitration), /execute_joint_trajectory
            (position or impedance)
  planner   RAMMP-CuRobo 2.1, shared: /rammp_curobo/plan_to_joints, set_world or update_scene (planner.world_via), and
            /reset (its own world back) -- it
            plans; we execute
  cameras   rammp-suite-software's drivers: colour and depth images, their camera_info, their /tf_static
  detection rammp-perception: SAM3's /perception/sam3/detect (boxes and masks) on either camera
  gripper   the engine library's ArmInterface (/setpoint/gripper), the rammp CLI's: under the node the engine's own
            self.arm commands it
  tf        ours: the scene camera's measured pose, arm_mount -> its link frame (rammp calibrate-scene), static

Joint vectors are degrees (folded, arm_joint_1..7) through joints(); joint_sample() and execute() carry the arm's raw
(unwrapped) radians, so a trajectory continues from the arm's own reading. tests/fake_robot.py implements the same
interface without ROS.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
import warnings
from collections import deque
from dataclasses import dataclass

import numpy as np

from rammp_feeding.camera import CameraModel, Intrinsics
from rammp_feeding.config import cfg
from rammp_feeding.geometry import fold, joint_delta, matrix_quat, quat_matrix

log = logging.getLogger("rammp_feeding")

JOINTS = ["arm_joint_%d" % i for i in range(1, 8)]
PROFILE_CUSTOM = 4                    # rammp_arm_interfaces/ImpedanceGains: the gains in `custom`


class RobotError(RuntimeError):
    """A node is missing, or answered with a failure. `source`: which part of the stack (ui_text.SOURCES: the failure
    panel's Source line), set where it is raised: raise RobotError.of("planner")("...")."""

    def __init__(self, *args, source=None):
        super().__init__(*args)
        self.source = source

    @classmethod
    def of(cls, source):
        return lambda *args: cls(*args, source=source)


@dataclass
class Detection:
    label: str
    score: float
    box: list[float]                  # x1 y1 x2 y2, source-image pixels
    mask: np.ndarray                  # bool, the source image's size


def image_array(msg) -> np.ndarray:
    """sensor_msgs/Image -> numpy: 16-bit as uint16 (depth mm, or a label image), colour as RGB uint8."""
    enc = msg.encoding.lower()
    if "16" in enc:
        return np.frombuffer(bytes(msg.data), np.uint16).reshape(msg.height, msg.width).copy()
    if enc == "32fc1":
        return (np.frombuffer(bytes(msg.data), np.float32).reshape(msg.height, msg.width) * 1000).astype(np.uint16)
    a = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.width, -1)
    return (a[..., ::-1] if enc.startswith("bgr") else a)[..., :3].copy()


def detections(msg) -> list[Detection]:
    """rammp_perception_interfaces/ObjectDetections -> the visible objects that carry a mask (SAM3 sends one for each)."""
    if not msg.label_image.height:
        return []
    labels = image_array(msg.label_image)
    out = []
    for o in msg.objects:
        mask = labels == o.mask_id
        if o.state == 0 and o.mask_id and mask.any():
            out.append(Detection(o.perception_class, float(o.score), [float(v) for v in o.box], mask))
    return out


def median_depth(frames: list[np.ndarray]) -> np.ndarray:
    """Per-pixel median of depth frames (mm), ignoring no-returns (0)."""
    s = np.stack(frames)
    m = np.where(s > 0, s, np.nan).astype(np.float32)
    with warnings.catch_warnings():                 # (a pixel with no return in any frame: 0, as the sensor's own)
        warnings.simplefilter("ignore", RuntimeWarning)
        d = np.nanmedian(m, axis=0)
    return np.nan_to_num(d, nan=0.0).astype(np.uint16)


def transform_msg(stamp, parent: str, child: str, T: np.ndarray):
    """geometry_msgs/TransformStamped: parent -> child (4 x 4)."""
    from geometry_msgs.msg import TransformStamped
    m = TransformStamped()
    m.header.stamp = stamp
    m.header.frame_id, m.child_frame_id = parent, child
    m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = (float(v) for v in T[:3, 3])
    m.transform.rotation.x, m.transform.rotation.y, m.transform.rotation.z, m.transform.rotation.w = matrix_quat(T[:3, :3])
    return m


def _info_topic(image_topic: str) -> str:
    return image_topic.rsplit("/", 1)[0] + "/camera_info"


class Camera:
    """One camera: its latest colour frame, the last couple of seconds of depth frames (kept as they arrive, decoded only
    when asked for), and its model (camera_info + tf)."""

    def __init__(self, colour_topic: str, depth_topic: str, depth_info_topic: str | None = None, check=None,
                 keep: int = 30):
        self.colour_topic, self.depth_topic = colour_topic, depth_topic
        self.depth_info_topic = depth_info_topic or _info_topic(depth_topic)
        self.colour = None                         # (arrival, the message)
        self.depth: deque = deque(maxlen=keep)     # (arrival, the message)
        self.info: dict = {}                       # "colour" / "depth" -> (Intrinsics, frame_id)
        self.model: CameraModel | None = None
        self.cv = threading.Condition()
        self.check = check or (lambda: None)

    def on_colour(self, msg) -> None:
        with self.cv:
            self.colour = (time.time(), msg)
            self.cv.notify_all()

    def on_depth(self, msg) -> None:
        with self.cv:
            self.depth.append((time.time(), msg))
            self.cv.notify_all()

    def _wait(self, t_end: float) -> bool:
        """Wait for the next frame, at most until t_end, in short slices so a cancel is seen: False once past it."""
        self.check()
        left = t_end - time.time()
        if left <= 0:
            return False
        self.cv.wait(min(left, 0.1))
        return True

    def frame(self, after: float = 0.0, wait_s: float = 3.0) -> tuple[float, np.ndarray]:
        """The newest colour frame that arrived after `after` (unix s): (arrival, RGB)."""
        self.check()
        t_end = time.time() + wait_s
        with self.cv:
            while self.colour is None or self.colour[0] <= after:
                if not self._wait(t_end):
                    raise RobotError.of("camera")("no colour frame on %s in %.0f s" % (self.colour_topic, wait_s))
            t, msg = self.colour
        return t, image_array(msg)

    def depth_median(self, frames: int, since: float, wait_s: float = 3.0, min_frames: int = 5) -> np.ndarray:
        """The median of the first `frames` depth frames that arrived after `since` (when the arm stopped): after
        wait_s, of what there is if at least min_frames."""
        t_end = time.time() + wait_s
        with self.cv:
            while True:
                got = [m for t, m in self.depth if t >= since]
                if len(got) >= frames:
                    got = got[:frames]
                    break
                if not self._wait(t_end):
                    if len(got) >= min_frames:
                        break
                    raise RobotError.of("camera")("only %d depth frames on %s in %.0f s" % (len(got), self.depth_topic, wait_s))
        return median_depth([image_array(m) for m in got])


class _Ctx:
    """The engine library's action context, by hand (the rammp CLI): never cancelled (Ctrl-C stops the command)."""

    def cancelled(self) -> bool:
        return False

    def checkpoint(self) -> None:
        pass


class Trajectory:
    """An executing ExecuteJointTrajectory goal."""

    def __init__(self, handle):
        self.handle = handle
        self.result_future = handle.get_result_async()

    def done(self) -> bool:
        return self.result_future.done()

    def result(self) -> tuple[int, str]:
        r = self.result_future.result().result
        return int(r.error_code), str(r.error_string)

    def cancel(self, wait_s: float = 2.0) -> None:
        f = self.handle.cancel_goal_async()
        t_end = time.time() + wait_s
        while not (f.done() and self.done()) and time.time() < t_end:
            time.sleep(0.01)


class Robot:
    def __init__(self, name: str = "rammp_feeding", *, node=None, group=None, roles=("camera", "scene_camera"),
                 check=None, static_tf=None, reset=None, token=None):
        """Standalone (node None): its own node and executor. Under the node: `node` and `group` the engine's, `roles`
        the cameras this action uses, `check()` raising once the action is cancelled, `static_tf(msg)` the engine's
        static broadcaster, `reset` its planner-reset publisher, `token` the orchestrator's execution token."""
        import rclpy
        from rclpy.action import ActionClient
        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        from rammp_arm_interfaces.action import ExecuteJointTrajectory
        from rammp_common_interfaces.msg import ControlStatus
        from rammp_curobo_interfaces.action import PlanToJoints, PlanToPose
        from rammp_curobo_interfaces.srv import SetWorld
        from rammp_perception_interfaces.srv import Detect
        from sensor_msgs.msg import CameraInfo, Image, JointState
        from std_msgs.msg import Empty, String

        self.check = check or (lambda: None)
        self._lock = threading.Lock()
        self._joint: tuple[float, np.ndarray, np.ndarray] | None = None     # (time, raw q rad, effort N.m)
        self._joint_stamp = -1.0
        self._ee: tuple[float, np.ndarray] | None = None      # (arrival, [fx fy fz tx ty tz]): /ee_state's wrench
        self._ee_sub = self._thresholds = None
        self._made = time.time()     # (the first sample of a topic waits ros.first_sample_s from here: discovery)
        self.estopped, self.arbitration, self.description = False, False, None
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._scope = self._executor = self._gripper = None
        if node is None:                   # the rammp CLI: a node of its own
            if not rclpy.ok():             # no rclpy signal handlers: Ctrl-C must reach the move in flight (it cancels)
                from rclpy.signals import SignalHandlerOptions
                rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
            from tf2_ros import Buffer, StaticTransformBroadcaster, TransformListener
            self.node = n = rclpy.create_node(name)
            cb = ReentrantCallbackGroup()
            sub = lambda t, topic, f, qos, group=cb: n.create_subscription(t, topic, f, qos, callback_group=group)  # noqa: E731
            client = lambda t, name: n.create_client(t, name, callback_group=cb)                                    # noqa: E731
            action = lambda t, name: ActionClient(n, t, name, callback_group=cb)                                    # noqa: E731
            pub = n.create_publisher
            self.tf = Buffer()
            self._tf_listener = TransformListener(self.tf, n, spin_thread=False)
            self._static_tf = StaticTransformBroadcaster(n).sendTransform
            joints_group = MutuallyExclusiveCallbackGroup()             # (in order: one at a time)
            self.token = list(bytes.fromhex(os.environ.get("RAMMP_ARM_TOKEN", "00" * 16)))
        else:                              # under the node: this action's scope on the engine's node
            from capability_engine.action_scope import ActionScope
            self.node = node
            self._scope = scope = ActionScope(node, group)
            sub = lambda t, topic, f, qos, group=None: scope.create_subscription(t, topic, f, qos)    # noqa: E731
            client, action, pub = scope.create_client, scope.create_action_client, scope.create_publisher
            self.tf = scope.create_tf_buffer()
            self._static_tf = static_tf
            joints_group = None
            self.token = list(token) if token else [0] * 16   # the orchestrator's, pushed to the engine

        def status(m):
            self.estopped, self.arbitration = bool(m.estopped), bool(m.arbitration_enabled)
        R = cfg.ros
        sub(JointState, str(R.joint_states), self._on_joints, qos_profile_sensor_data, joints_group)
        sub(ControlStatus, str(R.control_status), status, latched)
        sub(String, str(R.robot_description), lambda m: setattr(self, "description", m.data), latched)
        self.cameras: dict[str, Camera] = {}
        for role in roles:
            s = cfg.get(role + ".streams", None)
            if not s:
                continue
            cam = self.cameras[role] = Camera(str(s.colour_topic), str(s.depth_topic), s.get("depth_info_topic", None),
                                              self.check, keep=2 * int(cfg.perception.depth_frames))
            sub(Image, cam.colour_topic, cam.on_colour, qos_profile_sensor_data)
            sub(Image, cam.depth_topic, cam.on_depth, qos_profile_sensor_data)
            for kind, topic in (("colour", _info_topic(cam.colour_topic)), ("depth", cam.depth_info_topic)):
                sub(CameraInfo, topic, lambda m, c=cam, k=kind: c.info.__setitem__(k, (Intrinsics.from_camera_info(m),
                                                                                        m.header.frame_id)),
                    qos_profile_sensor_data)
        self._exec = action(ExecuteJointTrajectory, str(R.execute_action))
        self._plan = action(PlanToJoints, str(R.plan_action))
        self._plan_pose = action(PlanToPose, str(R.plan_pose_action))
        self._world = client(SetWorld, str(R.set_world_service))
        self._reset = reset or pub(Empty, str(R.planner_reset), 1)
        self._detect = client(Detect, str(R.detect_service))
        self._types = dict(Execute=ExecuteJointTrajectory, Plan=PlanToJoints, PlanPose=PlanToPose, SetWorld=SetWorld,
                           Detect=Detect, Empty=Empty)
        self._sub, self._client = sub, client
        from rammp_feeding import force
        if force.in_use():                 # (every force.* switch off: /ee_state is never subscribed)
            self._subscribe_ee()
        self._odom: tuple[float, dict] | None = None          # (arrival, the base's pose in odom: x, y, yaw)
        if R.get("base_odom", None):       # (read only: where the chair is, for the fork's put-back)
            try:
                from nav_msgs.msg import Odometry
                sub(Odometry, str(R.base_odom), self._on_odom, latched)
            except ImportError as e:       # (never in the way of the action: the put-back goes as before)
                log.warning("  %s not read (%s)", R.base_odom, e)
        if node is None:
            from rclpy.executors import MultiThreadedExecutor
            self._executor = MultiThreadedExecutor(num_threads=4)
            self._executor.add_node(self.node)
            self._spinner = threading.Thread(target=self._executor.spin, daemon=True)
            self._spinner.start()

    def _sleep(self, s: float) -> None:
        self.check()
        time.sleep(s)

    # ------------------------------------------------------------------ the models the stack serves
    def robot_description(self, wait_s: float = 3.0) -> str | None:
        """The arm's URDF as its description node publishes it (ros.robot_description, latched), or None."""
        t_end = time.time() + wait_s
        while self.description is None and time.time() < t_end:
            self._sleep(0.05)
        return self.description

    def transform(self, target: str, source: str, wait_s: float = 3.0) -> np.ndarray:
        """target <- source (4 x 4), from /tf and /tf_static."""
        from rclpy.duration import Duration
        from rclpy.time import Time
        t_end, t = time.time() + wait_s, None
        while t is None:
            self.check()
            try:
                t = self.tf.lookup_transform(target, source, Time(), timeout=Duration(seconds=0.2))
            except Exception as e:  # noqa: BLE001
                if time.time() > t_end:
                    raise RobotError.of("camera")("no transform %s <- %s (%s)" % (target, source, e))
        T = np.eye(4)
        T[:3, :3] = quat_matrix([t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w])
        T[:3, 3] = [t.transform.translation.x, t.transform.translation.y, t.transform.translation.z]
        return T

    def camera_model(self, role: str, wait_s: float = 5.0) -> CameraModel:
        """The camera as its driver describes it: both camera_info, and depth -> colour from its /tf_static."""
        cam = self.cameras[role]
        if cam.model is None:
            t_end = time.time() + wait_s
            while len(cam.info) < 2:
                if time.time() > t_end:
                    raise RobotError.of("camera")("no camera_info on %s / %s" % (_info_topic(cam.colour_topic), cam.depth_info_topic))
                self._sleep(0.05)
            (ci, cf), (di, df) = cam.info["colour"], cam.info["depth"]
            cam.colour_frame, cam.depth_frame = cf, df
            cam.model = CameraModel(ci, di, np.eye(4) if cf == df else self.transform(cf, df, wait_s))
        return cam.model

    def publish_static(self, parent: str, child: str, T: np.ndarray) -> None:
        """A static transform parent -> child (ours: the scene camera's measured pose)."""
        m = transform_msg(self.node.get_clock().now().to_msg(), parent, child, T)
        if self._static_tf is None:
            raise RobotError("no static broadcaster here")
        self._static_tf(m)

    # ------------------------------------------------------------------ state
    def _on_joints(self, m) -> None:
        idx = {name: i for i, name in enumerate(m.name)}
        if not all(j in idx for j in JOINTS):
            return
        q = np.array([m.position[idx[j]] for j in JOINTS])
        e = np.array([m.effort[idx[j]] if len(m.effort) > idx[j] else 0.0 for j in JOINTS])
        stamp = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        with self._lock:
            if stamp and stamp < self._joint_stamp:       # (callbacks may run concurrently: never step back)
                return
            self._joint, self._joint_stamp = (time.time(), q, e), stamp

    def _first(self, topic: str, wait_s: float, t0: float, got: bool) -> float:
        """The wait for a read of `topic`: wait_s once a sample has arrived; before the first, at least
        ros.first_sample_s from when this Robot was made (a new node's discovery and matching: 0.4-1.7 s in the twin,
        more participants on the robot). A first sample later than 2 s is logged."""
        if got:
            return wait_s
        return max(wait_s, float(cfg.ros.get("first_sample_s", 10.0)) - (t0 - getattr(self, "_made", t0)))

    def _first_came(self, topic: str, came: bool) -> None:
        if came and time.time() - getattr(self, "_made", time.time()) > 2.0:
            log.info("    the first %s came %.1f s after the node was made (DDS discovery)", topic,
                     time.time() - self._made)

    def joint_sample(self, wait_s: float = 2.0) -> tuple[float, np.ndarray, np.ndarray]:
        """(time, raw joints rad as the driver reports them, joint torques N.m). Every move in flight and every wait on
        the arm polls this: it raises the action's cancel (check()). The first after the Robot is made waits up to
        ros.first_sample_s (_first); every later read wait_s, and a sample is fresh under 0.5 s old."""
        self.check()
        t0 = time.time()
        with self._lock:
            first = self._joint is None
        wait = self._first(str(cfg.ros.joint_states), wait_s, t0, not first)
        t_end = t0 + wait
        while True:
            with self._lock:
                s = self._joint
            if s is not None and time.time() - s[0] < 0.5:
                self._first_came(str(cfg.ros.joint_states), first)
                return s
            if time.time() > t_end:
                raise RobotError.of("arm_driver")("no fresh %s in %.1f s -- is the arm node running?" % (cfg.ros.joint_states, wait))
            self._sleep(0.003)

    def joints(self) -> list[float]:
        return [float(v) for v in fold(np.degrees(self.joint_sample()[1]))]

    # ------------------------------------------------------------------ the force on the tool (rammp_feeding/force.py)
    def _subscribe_ee(self) -> None:
        if self._ee_sub is None:
            from rammp_arm_interfaces.msg import EeState
            from rclpy.qos import qos_profile_sensor_data
            self._ee_sub = self._sub(EeState, str(cfg.ros.ee_state), self._on_ee, qos_profile_sensor_data)

    def _on_ee(self, m) -> None:
        f, t = m.wrench.force, m.wrench.torque
        w = np.array([f.x, f.y, f.z, t.x, t.y, t.z], float)
        with self._lock:
            self._ee = (time.time(), w)

    def ee_wrench(self, max_age_s: float, wait_s: float = 1.0) -> tuple[float, np.ndarray]:
        """The arm driver's own estimate of the wrench the world applies to the tool (/ee_state: arm_mount's axes, N and
        N.m, its momentum observer while its contact detection runs): (arrival, [fx fy fz tx ty tz]). RobotError when
        none arrived in the last max_age_s (within wait_s: the first after subscribing), or it is NaN (the arm faulted).
        Polls the action's cancel."""
        self._subscribe_ee()
        self.check()
        t0 = time.time()
        with self._lock:
            first = self._ee is None
        if first:           # (its subscription is made at the first read: discovery from here, not from the Robot)
            self._ee_made = getattr(self, "_ee_made", None) or t0
            wait_s = max(wait_s, float(cfg.ros.get("first_sample_s", 10.0)) - (t0 - self._ee_made))
        t_end = t0 + wait_s
        while True:
            with self._lock:
                s = self._ee
            if s is not None and time.time() - s[0] <= max_age_s:
                if first and time.time() - self._ee_made > 2.0:
                    log.info("    the first %s came %.1f s after subscribing (DDS discovery)", cfg.ros.ee_state,
                             time.time() - self._ee_made)
                if not np.all(np.isfinite(s[1])):
                    raise RobotError.of("arm_driver")("the arm's force estimate (%s) is NaN: the arm reports a fault" % cfg.ros.ee_state)
                return s
            if time.time() > t_end:
                raise RobotError.of("arm_driver")("no fresh force estimate on %s (none in the last %.2f s) -- is the arm node 2.0 or "
                                 "newer, and running?" % (cfg.ros.ee_state, max_age_s))
            self._sleep(0.003)

    # ------------------------------------------------------------------ where the chair is (the base's odometry)
    def _on_odom(self, m) -> None:
        p, q = m.pose.pose.position, m.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        with self._lock:
            self._odom = (time.time(), dict(x=float(p.x), y=float(p.y), yaw=float(yaw)))

    def base_pose(self, wait_s: float = 1.0, max_age_s: float = 1.0) -> dict | None:
        """The chair's pose in odom as the MIB's wheel odometry last said it (ros.base_odom): dict(x, y, yaw: rad), or
        None where none fresher than max_age_s came within wait_s (no base, not subscribed). Never raises but the
        action's cancel."""
        t_end = time.time() + wait_s
        while True:
            with self._lock:
                s = self._odom
            if s is not None and time.time() - s[0] <= max_age_s:
                return dict(s[1])
            if time.time() > t_end:
                return None
            self._sleep(0.01)

    CONTACT_PROFILES = {"default": 0, "sensitive": 1, "loose": 2}   # SetContactThresholds.PROFILE_*

    def set_contact_profile(self, name: str, cancellable: bool = True, wait_s: float = 2.0) -> tuple[int, list[float]]:
        """The arm driver's contact thresholds to one of its profiles (default, sensitive, loose) by
        /set_contact_thresholds, with the token: (the profile active after the call, its thresholds N.m). They hold until
        the next call. cancellable=False: not interrupted by the action's cancel (restoring them as it ends). RobotError
        when the driver refuses or does not answer."""
        from rammp_arm_interfaces.srv import SetContactThresholds
        if self._thresholds is None:
            self._thresholds = self._client(SetContactThresholds, str(cfg.ros.contact_thresholds))
        if not self._thresholds.wait_for_service(timeout_sec=wait_s):
            raise RobotError.of("arm_driver")("the arm's %s is not up" % cfg.ros.contact_thresholds)
        req = SetContactThresholds.Request(profile=self.CONTACT_PROFILES[name], custom=[], token=self.token)
        fut = self._thresholds.call_async(req)
        if cancellable:
            r = self._wait(fut, wait_s, "the arm did not answer %s" % cfg.ros.contact_thresholds)
        else:
            t_end = time.time() + wait_s
            while not fut.done() and time.time() < t_end:
                time.sleep(0.005)
            if not fut.done():
                raise RobotError.of("arm_driver")("the arm did not answer %s" % cfg.ros.contact_thresholds)
            r = fut.result()
        if not r.accepted:
            raise RobotError.of("arm_driver")("the arm refused its %s contact thresholds: %s" % (name, r.message))
        return int(r.profile), [float(v) for v in r.thresholds]

    # ------------------------------------------------------------------ the arm
    def execute(self, positions_rad: np.ndarray, times_s: list[float], impedance: dict | None = None,
                path_tolerance_rad: float | None = None, goal_tolerance_rad: float | None = None,
                replace: bool = False, velocities_rad_s: np.ndarray | None = None,
                accelerations_rad_s2: np.ndarray | None = None) -> Trajectory:
        """Start a joint trajectory (raw radians, continuous from the arm's own reading; times from now).
        When velocities_rad_s (and optionally accelerations_rad_s2) are supplied for every point,
        kinova-gen3-ros2 uses cubic or quintic Hermite spline interpolation instead of piecewise linear.
        replace: it replaces the goal in flight (the driver's LATEST_WINS: leaving a compliant hold),
        else queued behind it."""
        from builtin_interfaces.msg import Duration
        from control_msgs.msg import JointTolerance
        from trajectory_msgs.msg import JointTrajectoryPoint
        g = self._types["Execute"].Goal()
        g.trajectory.joint_names = JOINTS
        has_v = velocities_rad_s is not None and len(velocities_rad_s) == len(positions_rad)
        has_a = has_v and accelerations_rad_s2 is not None and len(accelerations_rad_s2) == len(positions_rad)
        for idx, (p, t) in enumerate(zip(positions_rad, times_s)):
            ns = int(round(t * 1e9))
            pt_kw = dict(positions=[float(v) for v in p],
                         time_from_start=Duration(sec=ns // 10**9, nanosec=ns % 10**9))
            if has_v:
                pt_kw["velocities"] = [float(v) for v in velocities_rad_s[idx]]
            if has_a:
                pt_kw["accelerations"] = [float(v) for v in accelerations_rad_s2[idx]]
            g.trajectory.points.append(JointTrajectoryPoint(**pt_kw))
        if path_tolerance_rad is not None:
            g.path_tolerance = [JointTolerance(name=j, position=float(path_tolerance_rad)) for j in JOINTS]
        if goal_tolerance_rad is not None:
            g.goal_tolerance = [JointTolerance(name=j, position=float(goal_tolerance_rad)) for j in JOINTS]
        g.control_mode = 1 if impedance else 0
        g.preemption = 1 if replace else 0           # queue: never preempt a move in flight (but a hold's end)
        if impedance:                                # (a position goal keeps the default gains: others are refused)
            g.gains.profile = PROFILE_CUSTOM
            g.gains.custom.kq = [float(v) for v in impedance["kq"]]
            g.gains.custom.zeta = float(impedance["zeta"])
            g.gains.custom.torque_limit = [float(v) for v in impedance["torque_limit"]]
        g.sender_id, g.token = self.node.get_name(), self.token
        if self.arbitration and not any(self.token):
            raise RobotError.of("arm_driver")("the arm enforces arbitration and this module holds no token (RAMMP_ARM_TOKEN, from the "
                             "orchestrator's /acquire_control)")
        if not self._exec.wait_for_server(timeout_sec=3.0):
            raise RobotError.of("arm_driver")("the arm's %s is not up -- is the arm node running?" % cfg.ros.execute_action)
        sent = self._exec.send_goal_async(g)
        try:
            handle = self._wait(sent, 5.0, "the arm did not answer the trajectory goal")
        except BaseException:                        # given up on (a timeout, Ctrl-C): never let it run unwatched
            t_end = time.time() + 2.0
            while not sent.done() and time.time() < t_end:
                time.sleep(0.01)
            if sent.done():
                if sent.result().accepted:
                    Trajectory(sent.result()).cancel()
            else:
                sent.add_done_callback(lambda f: f.result().accepted and f.result().cancel_goal_async())
            raise
        if not handle.accepted:
            raise RobotError.of("arm_driver")("the arm rejected the trajectory goal (its log says why)")
        return Trajectory(handle)

    # ------------------------------------------------------------------ the planner
    def plan_joints(self, start_deg, goal_deg, timeout_s: float) -> tuple[np.ndarray, np.ndarray]:
        """A collision-free path (cuRobo): (positions N x 7 deg, unwrapped from start; times s)."""
        g = self._types["Plan"].Goal()
        g.start_joints = [math.radians(float(v)) for v in start_deg]
        goal = np.asarray(start_deg, float) + joint_delta(start_deg, goal_deg)     # (2/4/6 never across +-180)
        g.target_joints = [math.radians(float(v)) for v in goal]
        return self._planned(self._plan, cfg.ros.plan_action, g, timeout_s)

    def plan_pose(self, start_deg, T, R, timeout_s: float, hold: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """A collision-free path (cuRobo) to the tool pose (T, R) in the base frame, the tool's orientation held on the
        way as `hold` says (PlanToPose: 1 HOLD_LEVEL, its tilt kept and its spin about the vertical free; 2 HOLD_FIXED):
        (positions N x 7 deg, unwrapped from start; times s). The planner verifies the hold and refuses a path that
        breaks it."""
        from rammp_feeding.geometry import matrix_quat
        g = self._types["PlanPose"].Goal()
        g.start_joints = [math.radians(float(v)) for v in start_deg]
        g.target.position.x, g.target.position.y, g.target.position.z = (float(v) for v in T)
        g.target.orientation.x, g.target.orientation.y, g.target.orientation.z, g.target.orientation.w = matrix_quat(R)
        g.hold = int(hold)
        return self._planned(self._plan_pose, cfg.ros.plan_pose_action, g, timeout_s)

    def _planned(self, client, name, g, timeout_s: float) -> tuple[np.ndarray, np.ndarray]:
        if not client.wait_for_server(timeout_sec=3.0):
            raise RobotError.of("planner")("the planner (%s) is not up" % name)
        handle = self._wait(client.send_goal_async(g), 5.0, "the planner did not answer")
        if not handle.accepted:
            raise RobotError.of("planner")("the planner rejected the goal")
        try:
            r = self._wait(handle.get_result_async(), timeout_s, "the planner did not finish in %.0f s" % timeout_s).result
        except BaseException:                        # given up on (a timeout, a cancel): the planner stops too
            handle.cancel_goal_async()
            raise
        if not r.success:
            raise RobotError.of("planner")("cuRobo found no collision-free path: %s" % r.message)
        pts = r.trajectory.points
        q = np.unwrap(np.array([p.positions for p in pts], float), axis=0)
        t = np.array([p.time_from_start.sec + 1e-9 * p.time_from_start.nanosec for p in pts])
        return np.degrees(q), t

    def set_world(self, path: str) -> None:
        if not self._world.wait_for_service(timeout_sec=3.0):
            raise RobotError.of("planner")("the planner's %s is not up" % cfg.ros.set_world_service)
        r = self._wait(self._world.call_async(self._types["SetWorld"].Request(world=path)), 30.0, "set_world timed out")
        if not r.success:
            raise RobotError.of("planner")("the planner refused the world %s: %s" % (path, r.message))

    def update_scene_client(self):
        """The planner's UpdateScene client, made on first use (planner.world_via update_scene only: with file, no
        client and no import of RAMMP-CuRobo 2.1's types)."""
        if getattr(self, "_update_scene", None) is None:
            from rammp_curobo_interfaces.srv import UpdateScene
            self._types["UpdateScene"] = UpdateScene
            self._update_scene = self._client(UpdateScene, str(cfg.ros.update_scene_service))
        return self._update_scene

    def set_obstacles(self, boxes: list[dict]) -> None:
        """Replace our boxes in the planner (UpdateScene, replace: the whole pool of added boxes, [] clears it), in
        arm.base_frame; the planner's boot world stays beside them (#38's, its rotation as the planner's own:
        scene.rpy_quat)."""
        from rammp_arm_interfaces.msg import CollisionBox
        from rammp_feeding.scene import rpy_quat

        client = self.update_scene_client()
        if not client.wait_for_service(timeout_sec=3.0):
            raise RobotError.of("planner")("the planner's %s is not up" % cfg.ros.update_scene_service)
        request = self._types["UpdateScene"].Request(frame_id=str(cfg.arm.base_frame), replace=True)
        for b in boxes:
            box = CollisionBox(name=str(b["name"]))
            p, q, d = box.pose.position, box.pose.orientation, box.dims
            p.x, p.y, p.z = map(float, b["position"])
            q.x, q.y, q.z, q.w = map(float, rpy_quat(b.get("rpy_deg", (0.0, 0.0, 0.0))))
            d.x, d.y, d.z = map(float, b["dims"])
            request.boxes.append(box)
        r = self._wait(client.call_async(request), 30.0, "update_scene timed out")
        if not r.success:
            raise RobotError.of("planner")("the planner refused the obstacles: %s" % r.message)
        log.info("  planner world: %d of ours sent, %d boxes in all (%s)", len(boxes), r.world_boxes, r.message)

    def reset_world(self) -> None:
        """The planner's own world back (its boot world, its configured layers), for its other clients."""
        self._reset.publish(self._types["Empty"]())

    def planner_listens(self) -> bool:
        return self.node.count_subscribers(str(cfg.ros.planner_reset)) > 0

    # ------------------------------------------------------------------ perception
    def detect(self, role: str, prompts: list[str], threshold: float) -> list[Detection]:
        """SAM3 on the camera's next colour frame: every prompt's objects (label = the prompt), with masks."""
        if not self._detect.wait_for_service(timeout_sec=3.0):
            raise RobotError.of("camera")("SAM3 (%s) is not up" % cfg.ros.detect_service)
        Req = self._types["Detect"].Request
        r = self._wait(self._detect.call_async(Req(prompts=list(prompts), image_topic=self.cameras[role].colour_topic,
                                                   score_threshold=float(threshold))), 30.0, "SAM3 did not answer")
        if not r.success:
            raise RobotError.of("camera")("SAM3: %s" % r.message)
        return detections(r.detections)

    # ------------------------------------------------------------------ the gripper
    def gripper(self, position: float, speed: float | None = None, force: float | None = None) -> None:
        """The fingers to `position` (0 open .. 1 closed) at `speed` (a fraction of the fastest) under `force` (a
        fraction: a current ceiling) through the engine library's ArmInterface (/setpoint/gripper, this module's
        token), back once they stop. The rammp CLI's: under the node, the engine's self.arm."""
        if self._scope is not None:
            raise RobotError.of("gripper")("under the engine the gripper is its self.arm's")
        g = self._gripper_arm()
        if not g.gripper(float(position), force=force, speed=speed):
            raise RobotError.of("gripper")("the gripper: %s" % (g.last_error or "refused"))

    def _gripper_arm(self):
        """The engine library's ArmInterface for the gripper (standalone: the rammp CLI's), made on first use."""
        if self._gripper is None:
            from capability_engine.arm import ArmInterface
            from rclpy.callback_groups import ReentrantCallbackGroup
            self._gripper = ArmInterface(self.node, ReentrantCallbackGroup(), standalone=True)
            self._gripper.begin_action(_Ctx(), bytes(self.token))
        return self._gripper

    def gripper_position(self) -> float | None:
        """Where the fingers are (0 open .. 1 closed), from the arm node's /gripper_state (the first read waits for its
        first sample: the library's ArmInterface); None when it serves none. Standalone only: under the engine the
        fingers are its self.arm's, read by the reader it passes in (engine.Feeding._gripper)."""
        if self._scope is not None:
            return None
        try:
            s = self._gripper_arm().gripper_state()
        except Exception:  # noqa: BLE001
            return None
        return float(s.position) if s.present else None

    # ------------------------------------------------------------------
    def _wait(self, fut, timeout_s: float, why: str):
        t_end = time.time() + timeout_s
        while not fut.done():
            if time.time() > t_end:
                raise RobotError(why)
            self._sleep(0.005)
        return fut.result()

    def close(self) -> None:
        """Under the node: destroy this action's entities (the engine's node lives on). Standalone: stop spinning before
        anything is destroyed (a thread left in the executor crashes the exit)."""
        if self._scope is not None:
            self._scope.close()
            return
        import rclpy
        if self._gripper is not None:
            self._gripper.end_action()
        try:
            self._executor.shutdown(timeout_sec=2.0)
            self._spinner.join(timeout=2.0)
            self.node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        rclpy.try_shutdown()
