"""The joystick as a selector in meal mode (meal.stick in config/rammp.yaml): the menu's items and the bite's pieces, as
fridge peering's shelf view steps between a shelf's items (rammp-kitchen-capability-engines,
capabilities/fridge_peering_mode: shelf_view.py, shelf_io.py, base_shared.py).

On this chair the joystick drives the chair. It selects only while the wheelchair base is in SHARED and ours: the MIB
then drives only on the token holder's TwistSetpoint (we send none, so the chair stays still) and broadcasts the stick
on /rammp/joystick/xy_twist instead. Fridge peering's way exactly (base_shared.SharedBase, ported as BaseHold):

  enter   /base/acquire_control (the MIB's ControlStatus token, owner meal.stick.base.owner_id), then DriveCommand
          REQUEST_SHARED on /rammp/drive_command every 0.5 s until MibStatus says SHARED (best effort), then no more
  check   still ours: MibStatus SHARED and fresh (base.status_timeout_s), and ControlStatus has not moved on (another
          node's grant, a revoke, the e-stop). Not ours: the stick is not read (a tap and the panel still work)
  exit    /base/release_control (from SHARED the MIB stops the chair and drops to IDLE), then DISABLE until IDLE: the
          chair stays still until the user re-enables driving at the HMI. At the action's end after a failure or a
          cancel (end_meal), as fridge peering exits
  hand    Done (end_meal), or the food found out of reach before the meal's first leg (the user may need to drive
  back    closer): once the stick has been centred centred_s (at most hand_back_wait_s; Stop ends the wait), exit, then
          ENABLE from IDLE: the joystick drives again. The MIB does not check the stick on ENABLE (a held stick drives
          at once), so ENABLE waits for it centred and is never sent after a cancel

One hold per meal (Hold, kept on the engine as _meal_hold): taken at the first menu where the stick may select, KEPT
across the legs and the menus after (the chair stays still while eating; no SHARED / IDLE / ENABLE cycling), used by
the bite's piece choice while it is ours, taken again at the next menu if it was lost, and let go exactly once, at the
action's end (end_meal, from Feeding._execute's finally).

Its endpoints are the node's, made once at its start (the MIB's docs: subscriptions made and destroyed repeatedly
sometimes never match): NodeStick. Nothing here calls /acquire_control, /release_control or /revoke_control (the arm's),
or publishes /estop.

Gestures (Choice, pure; gestures.StickInput and its thresholds, as shelf view's): a flick left or right steps the
selection in picture order (no auto-repeat; re-armed once the stick is back near centre); held forward (up) for
confirm_hold_s it confirms the selection, as its button would; held back (down) for exit_hold_s it is Done (the menu
only). Shelf view itself has no stick confirm (Grab is a panel button there): the forward hold is this module's, a hold
rather than a flick so a knock never starts the arm. A tap on an item selects it; a tap on the selected one confirms.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

from rammp_feeding.ramms_ui_tools.gestures import (DOWN, LEFT, RIGHT, UP, Centred, Event, FreshStick, GestureParams,
                                                   StickInput)

log = logging.getLogger("rammp")

DEFAULTS = dict(use=True, topic="/rammp/joystick/xy_twist", timeout_s=0.25, fire=0.5, rearm=0.2,
                confirm_hold_s=0.8, exit_hold_s=1.5, centred_max=0.05, centred_s=0.5, no_stick_s=5.0,
                hand_back_wait_s=10.0,
                base=dict(owner_id="feeding", profile=0, enter_timeout_s=3.0, status_timeout_s=1.5,
                          hand_back_timeout_s=5.0))

SELECT, CONFIRM, EXIT = "select", "confirm", "exit"


def is_cancel(e: BaseException) -> bool:
    """capability_engine's Cancelled (an Exception subclass: a bare `except Exception` swallows a Stop) -- by name, so
    the tests' stand-in counts too."""
    return any(c.__name__ == "Cancelled" for c in type(e).__mro__)


def S() -> dict:
    """meal.stick, read afresh, over DEFAULTS."""
    from rammp_feeding.config import cfg
    d = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    for k, v in dict(cfg.get("meal.stick", {}) or {}).items():
        if v is None:
            continue
        d[k] = dict(d[k], **{a: b for a, b in dict(v).items() if b is not None}) if isinstance(d.get(k), dict) else v
    return d


@dataclass(frozen=True)
class Got:
    """What an input did: SELECT (key: the newly selected item), CONFIRM (key: go with it) or EXIT (Done)."""
    kind: str
    key: str | None = None
    by: str = ""                                            # "stick" or "tap"


class Choice:
    """The selection among keys (picture order, left to right) by the stick and by taps. Pure: samples, times and taps
    in, Got out. exits: whether holding the stick back means Done (the menu: yes; the bite's pieces: no)."""

    def __init__(self, keys, selected=None, P: dict | None = None, exits: bool = True):
        P = dict(DEFAULTS, **(P or {}))
        self.keys = list(keys)
        self.i = self.keys.index(selected) if selected in self.keys else (0 if self.keys else None)
        base = dict(fire=float(P["fire"]), rearm=float(P["rearm"]), centred_max=float(P["centred_max"]),
                    centred_s=float(P["centred_s"]))
        self._go = StickInput(GestureParams(exit_hold_s=float(P["confirm_hold_s"]), **base))
        self._out = StickInput(GestureParams(exit_hold_s=float(P["exit_hold_s"]), **base)) if exits else None
        self.exits = bool(exits)
        self.disarm()

    @property
    def selected(self) -> str | None:
        return None if self.i is None else self.keys[self.i]

    def select(self, key) -> bool:
        """key selected (by the engine: the default following a tap); False when it is not one of the keys."""
        if key not in self.keys:
            return False
        self.i = self.keys.index(key)
        return True

    def can_step(self, d: str) -> bool:
        if self.i is None:
            return False
        return (d == LEFT and self.i > 0) or (d == RIGHT and self.i < len(self.keys) - 1)

    def stick(self, sample, t: float) -> Got | None:
        """One stick sample ((x, y), x right and y forward in [-1, 1]; None: none fresh, or the stick is not ours)."""
        ev = self._go.update(sample, t, self.can_step, {UP})
        out = self._out.update(sample, t, None, {DOWN}) if self._out is not None else None
        if ev is not None and ev.kind == "step":
            self.i += 1 if ev.direction == RIGHT else -1
            self._out_reset()
            return Got(SELECT, self.selected, "stick")
        if ev is not None and ev.kind == "exit" and self.i is not None:
            self.disarm()
            return Got(CONFIRM, self.selected, "stick")
        if out is not None and out.kind == "exit":
            self.disarm()
            return Got(EXIT, None, "stick")
        return None

    def _out_reset(self) -> None:
        if self._out is not None:
            self._out.disarm()

    def tap(self, key) -> Got | None:
        """A tap on an item (key; None: on nothing). The selected one: confirm; another: select it."""
        if key is None or key not in self.keys:
            return None
        if key == self.selected:
            return Got(CONFIRM, key, "tap")
        self.i = self.keys.index(key)
        self.disarm()                                        # (a stick held while tapping must not step off it)
        return Got(SELECT, key, "tap")

    def countdown(self, t: float) -> tuple[str, float] | None:
        """(CONFIRM or EXIT, fraction held) while a hold runs, else None: drawn as the info band's fill."""
        c = self._go.countdown(t)
        if c is not None:
            return CONFIRM, c[1]
        c = self._out.countdown(t) if self._out is not None else None
        return (EXIT, c[1]) if c is not None else None

    def moved(self, sample) -> bool:
        """Whether a sample is off centre past rearm (the bite's countdown restarts on any use of the stick)."""
        return sample is not None and max(abs(sample[0]), abs(sample[1])) >= self._go.params.rearm

    def disarm(self) -> None:
        """Ignore the stick until it is back near centre: a stick already held (driving up to the table) never fires."""
        self._go.disarm()
        self._out_reset()


def wait_centred(get, now, sleep, P: dict, cancelled, on_wait=None) -> bool:
    """True once the stick has been centred centred_s (continuously), False when no sample came for no_stick_s, the
    stick was not centred within hand_back_wait_s, or the action was cancelled (Stop: on_wait polls the panel):
    driving is then NOT handed back (the base is left IDLE). Shelf view's _exit's wait, bounded."""
    centred = Centred(GestureParams(fire=float(P["fire"]), rearm=float(P["rearm"]),
                                    centred_max=float(P["centred_max"]), centred_s=float(P["centred_s"])))
    last = t0 = now()
    limit = float(P.get("hand_back_wait_s", DEFAULTS["hand_back_wait_s"]))
    while not cancelled():
        t = now()
        if t - t0 > limit:
            return False
        s = get(t)
        if centred.update(s, t):
            return True
        if s is not None:
            last = t
        elif t - last > float(P["no_stick_s"]):
            return False
        if on_wait is not None:
            on_wait()
        sleep(0.05)
    return False


# ------------------------------------------------------------------ the node's side (ROS)
STATE_NAMES = {0: "INITIALIZING", 1: "IDLE", 2: "ENABLED", 3: "ERROR", 4: "AUTONOMOUS", 5: "SHARED", 6: "ESTOP",
               7: "PUSH_ASSIST"}
REPEAT_S = 0.5                                              # DriveCommand repeat period (MibStatus ticks every 500 ms)
CALL_TIMEOUT_S = 3.0
SERVICE_WAIT_S = 2.0
DISABLE_TRIES = 10
ENABLE_TRIES = 10


class BaseHold:
    """fridge_peering_mode's base_shared.SharedBase, ported (its logic unchanged; feeding's logger; enter() abandonable
    from another thread: the menu starts it on a thread and may be done before the MIB answers)."""

    def __init__(self, node, B: dict):
        from rammp_base_interfaces.msg import DriveCommand, MibStatus
        from rammp_common_interfaces.msg import ControlStatus
        from rammp_common_interfaces.srv import AcquireControl, ReleaseControl
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        self.DriveCommand, self.MibStatus = DriveCommand, MibStatus
        self._Acquire, self._Release = AcquireControl, ReleaseControl
        self.owner_id = str(B["owner_id"])
        self.profile = int(B["profile"])
        self.status_timeout_s = float(B["status_timeout_s"])
        self._lock = threading.Lock()
        self.state = None
        self._status_at = 0.0
        self.error_message = ""
        self.token = None                                    # held only while the base is ours
        self.generation = None
        self.lost = ""
        self._wanted = None                                  # (request, the state that answers it, tries left or None)
        self._asked_shared = False
        self._want_held = False                              # (enter() on a thread: exit() meanwhile abandons it)
        self.acquired = False                                # (ever acquired this meal: a failed SHARED left it IDLE)
        best_effort = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        group = ReentrantCallbackGroup()
        node.create_subscription(MibStatus, "/rammp/mib/status", self._safe(self._on_status), best_effort,
                                 callback_group=group)
        node.create_subscription(ControlStatus, "/base/control_status", self._safe(self._on_control), 10,
                                 callback_group=group)
        self._drive_pub = node.create_publisher(DriveCommand, "/rammp/drive_command", best_effort)
        self._acquire = node.create_client(AcquireControl, "/base/acquire_control", callback_group=group)
        self._release = node.create_client(ReleaseControl, "/base/release_control", callback_group=group)
        node.create_timer(REPEAT_S, self._safe(self._repeat), callback_group=group)

    @staticmethod
    def _safe(fn):
        def cb(*a):
            try:
                fn(*a)
            except Exception as e:  # noqa: BLE001        (a callback never takes the executor down)
                log.warning("  base hold: %s failed (%s: %s)", fn.__name__, type(e).__name__, e)
        return cb

    # ---- callbacks (never block)
    def _on_status(self, msg) -> None:
        with self._lock:
            if msg.system_state != self.state and self.state is not None:
                log.info("  base: %s -> %s", STATE_NAMES.get(self.state, self.state),
                         STATE_NAMES.get(msg.system_state, msg.system_state))
            self.state = msg.system_state
            self._status_at = time.monotonic()
            self.error_message = msg.error_message
            if self.token is not None and self._asked_shared and self._wanted is None:
                if msg.system_state != self.MibStatus.SYSTEM_STATE_SHARED and not self.lost:
                    self.lost = "the base left SHARED (%s: %s)" % (STATE_NAMES.get(msg.system_state, "?"),
                                                                   msg.error_message)

    def _on_control(self, msg) -> None:
        with self._lock:
            if self.token is None or self.generation is None:
                return
            gen = int(msg.generation)
            if gen < self.generation:
                return
            if gen > self.generation:
                self.lost = "another grant took the base (owner %r)" % msg.owner_id
            elif not msg.owned or msg.owner_id != self.owner_id:
                self.lost = "the base was released or revoked" + (" (e-stop)" if msg.estopped else "")

    def _repeat(self) -> None:
        with self._lock:
            wanted, state = self._wanted, self.state
            if wanted is None:
                return
            request, answer, tries = wanted
            if state == answer:
                self._wanted = None
                return
            if tries is not None:
                if tries <= 0:
                    self._wanted = None
                    return
                self._wanted = (request, answer, tries - 1)
        self._drive_pub.publish(self.DriveCommand(request=request, profile=self.profile, push_assist=False))

    # ---- the action's side
    def _call(self, client, request):
        if not client.wait_for_service(timeout_sec=SERVICE_WAIT_S):
            return None, "no %s (is the MIB on the network?)" % client.srv_name
        done, fut = threading.Event(), client.call_async(request)
        fut.add_done_callback(lambda _: done.set())
        if not done.wait(CALL_TIMEOUT_S):
            return None, "%s did not answer in %g s" % (client.srv_name, CALL_TIMEOUT_S)
        return fut.result(), ""

    def state_name(self) -> str:
        with self._lock:
            return STATE_NAMES.get(self.state, "no /rammp/mib/status")

    def enter(self, cancelled, timeout_s: float) -> tuple[bool, str]:
        """(True, "") once the base is SHARED and ours, else (False, why), released again. cancelled(): give up."""
        with self._lock:
            self._want_held = True
        res, why = self._call(self._acquire, self._Acquire.Request(owner_id=self.owner_id))
        if res is None:
            return False, why
        if not res.accepted:
            return False, "/base/acquire_control refused: %s" % res.message
        with self._lock:
            self.token = [int(b) for b in res.token]
            self.acquired = True
            self.generation = int(res.generation)
            self.lost = ""
            abandoned = not self._want_held
            self._asked_shared = not abandoned               # (abandoned: the token released, no DISABLE sent)
            shared = self.MibStatus.SYSTEM_STATE_SHARED
            if self.state != shared and not abandoned:
                self._wanted = (self.DriveCommand.REQUEST_SHARED, shared, None)
        if abandoned:                                        # (exit() came while the acquire was in flight)
            self.exit()
            return False, "let go before the base answered"
        log.info("  base: acquired (generation %d); asking for SHARED", res.generation)
        self._repeat()
        deadline = time.monotonic() + float(timeout_s)
        while True:
            with self._lock:
                ok = self.state == self.MibStatus.SYSTEM_STATE_SHARED and self.token is not None
                gone = self.token is None or not self._want_held
                if ok:
                    self._wanted = None
            if ok:
                log.info("  base: SHARED -- the joystick selects, the chair stays still")
                return True, ""
            if gone or cancelled():
                self.exit()
                return False, "let go before the base was SHARED"
            if time.monotonic() > deadline:
                why = "the base did not enter SHARED within %g s (it is %s: %s)" % (timeout_s, self.state_name(),
                                                                                    self.error_message)
                self.exit()
                return False, why
            time.sleep(0.05)

    def check(self) -> str:
        """"" while the base is SHARED and ours, else why not."""
        with self._lock:
            if self.token is None:
                return "the base is not ours"
            if self.lost:
                return self.lost
            age = time.monotonic() - self._status_at
            if age > self.status_timeout_s:
                return "no /rammp/mib/status for %.1f s" % age
            if self.state != self.MibStatus.SYSTEM_STATE_SHARED:
                return "the base is %s, not SHARED" % STATE_NAMES.get(self.state, "?")
        return ""

    def exit(self) -> None:
        """Release the token and DISABLE (only if SHARED was asked for). Never raises."""
        with self._lock:
            token, asked = self.token, self._asked_shared
            self.token, self.generation, self._asked_shared = None, None, False
            self._wanted = None
            self._want_held = False
        if token is not None:
            try:
                res, why = self._call(self._release, self._Release.Request(token=token))
                if res is None or not res.released:
                    log.warning("  base: release: %s", why or res.message)
            except Exception as e:  # noqa: BLE001        (the way out must not fail)
                log.warning("  base: release failed (%s)", e)
        if asked:
            with self._lock:
                idle = self.MibStatus.SYSTEM_STATE_IDLE
                if self.state != idle:
                    self._wanted = (self.DriveCommand.REQUEST_DISABLE, idle, DISABLE_TRIES)
            self._repeat()
            log.info("  base: released; it goes to IDLE -- driving is re-enabled at the HMI")

    def hand_back(self, ready, cancelled, timeout_s: float) -> str:
        """exit(), then ENABLE from IDLE once ready() (the stick still centred): "" once ENABLED, else why not (the
        base left IDLE). Never raises; nothing sent once cancelled()."""
        S_ = self.MibStatus
        self.exit()
        deadline = time.monotonic() + float(timeout_s)

        def wait_for(cond, what):
            while not cond():
                if cancelled():
                    return "cancelled while waiting for %s" % what
                if time.monotonic() > deadline:
                    return "no %s within %g s (the base is %s)" % (what, timeout_s, self.state_name())
                time.sleep(0.05)
            return ""
        why = wait_for(lambda: self.state == S_.SYSTEM_STATE_IDLE, "IDLE") or wait_for(ready, "centred stick")
        if why:
            log.warning("  base: not handed back: %s", why)
            return why
        with self._lock:
            self._wanted = (self.DriveCommand.REQUEST_ENABLE, S_.SYSTEM_STATE_ENABLED, ENABLE_TRIES)
        self._repeat()
        why = wait_for(lambda: self.state == S_.SYSTEM_STATE_ENABLED, "ENABLED")
        with self._lock:
            self._wanted = None
        if why:
            log.warning("  base: not handed back: %s", why)
            return why
        log.info("  base: ENABLED -- the joystick drives the chair again")
        return ""


class NodeStick:
    """The joystick (XYTwist on meal.stick.topic, best effort as the HMI sends it) and the base (BaseHold) for the
    node's life. Made once in the node's __init__ (Feeding._watch_stick)."""

    def __init__(self, node, P: dict | None = None):
        from rammp_peripheral_interfaces.msg import XYTwist
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.qos import qos_profile_sensor_data
        P = P or S()
        self.P = P
        self.fresh = FreshStick(float(P["timeout_s"]))
        node.create_subscription(XYTwist, str(P["topic"]),          # (best effort, as the HMI sends it: a reliable
                                 lambda m: self.fresh.put(float(m.x), float(m.y), time.monotonic()),   # one gets none)
                                 qos_profile_sensor_data, callback_group=ReentrantCallbackGroup())
        self.base = BaseHold(node, P["base"])


class Hold:
    """The meal's hold on the base (see the module note): start() takes it on a thread (and again after a loss), the
    stick read only while the base is SHARED and ours (sample() None otherwise), release(how) lets it go: "idle" (exit)
    or "hand_back" (centred first, then ENABLE). None of it raises into the meal."""

    def __init__(self, node_stick: NodeStick | None, cancelled, now=time.monotonic):
        self.ns, self.cancelled, self.now = node_stick, cancelled, now
        self._thread = None
        self.why = "" if node_stick is not None else "no joystick on this node (meal.stick.use, or no MIB interfaces)"
        self.released = False

    def start(self) -> None:
        """Take the base, unless it is ours already or being taken. Taken and lost since (another grant, the base left
        SHARED): let go first, then taken again."""
        if self.ns is None or self.released or self.ours():
            return
        if self._thread is not None and self._thread.is_alive():
            return
        base, B = self.ns.base, self.ns.P["base"]
        lost = base.token is not None

        def run():
            try:
                if lost:
                    log.info("  [meal_mode] the base was lost (%s): taking it again", base.check())
                    base.exit()
                ok, why = base.enter(self.cancelled, float(B["enter_timeout_s"]))
                if not ok:
                    self.why = why
                    log.warning("  [meal_mode] the joystick does not select (taps and the panel do): %s", why)
            except Exception as e:  # noqa: BLE001
                self.why = "%s: %s" % (type(e).__name__, e)
                log.warning("  [meal_mode] the base was not held: %s", self.why)
        self._thread = threading.Thread(target=run, name="meal_base_hold", daemon=True)
        self._thread.start()

    def ours(self) -> bool:
        return self.ns is not None and self.ns.base.check() == ""

    def sample(self, t: float | None = None):
        """The stick now ((x, y)), or None: not fresh, or the base is not SHARED and ours (the chair could drive)."""
        if not self.ours():
            return None
        return self.ns.fresh.get(self.now() if t is None else t)

    def release(self, how: str = "idle", on_wait=None, cancelled=None) -> str:
        """Let the base go, once: "idle" (DISABLE: the chair stays still) or "hand_back" (the stick centred, at most
        hand_back_wait_s, then ENABLE). cancelled: what ends the wait (default: the action's). -> what happened."""
        if self.ns is None:
            return "not held"
        self.released = True
        stop = cancelled or self.cancelled
        base = self.ns.base
        if how != "hand_back" or stop():
            base.exit()
            return "idle"
        if not base.acquired:                                # (never taken: nothing of ours to hand back)
            base.exit()
            return "not held"
        P = self.ns.P
        if not wait_centred(self.ns.fresh.get, self.now, time.sleep, P, stop, on_wait):
            base.exit()
            log.warning("  [meal_mode] the joystick was not centred within %.0f s (or sent nothing, or Stop): driving "
                        "NOT handed back (re-enable it at the HMI)", float(P.get("hand_back_wait_s", 10.0)))
            return "idle: the stick not centred"
        P_c = float(P["centred_max"])

        def ready():
            s = self.ns.fresh.get(self.now())
            return s is None or (s[0] ** 2 + s[1] ** 2) ** 0.5 <= P_c
        why = base.hand_back(ready, stop, float(P["base"]["hand_back_timeout_s"]))
        return "enabled" if not why else "idle: %s" % why


LET_GO_TEXT = "Let go of the joystick to drive."
HMI_TEXT = "Driving is off: turn it back on at the joystick's screen."


def hand_back(hold: Hold, ui, ctx) -> str:
    """Driving handed back with the panel saying so ("Let go of the joystick to drive.", Stop) and Stop read while
    it waits -> "" (handed back, or nothing of ours) or HMI_TEXT (left IDLE). Never raises."""
    said = []

    def stopped():
        return bool(ctx.cancelled()) or bool(getattr(ui, "user_stopped", False))

    def on_wait():
        try:
            if not said:
                said.append(1)
                ui.send(LET_GO_TEXT, [{"button_id": "stop", "label": "Stop"}])
            poll = getattr(ui, "_wait", None)
            if callable(poll):
                poll(set(), 0.0, raise_on_cancel=False)       # (Stop: the run cancelled, the wait ends)
        except Exception:  # noqa: BLE001
            pass
    try:
        got = hold.release("hand_back", on_wait, cancelled=stopped)
    except Exception as e:  # noqa: BLE001
        got = "idle: %s" % e
    log.info("  [meal_mode] the base handed back: %s", got)
    return "" if got in ("enabled", "not held") else HMI_TEXT


def end_meal(engine, ui, ctx, ok: bool) -> str:
    """The action's end (Feeding._execute's finally, meal_mode): the meal's hold let go exactly once -- ok (it ended
    with Done, or the menu's idle end): driving handed back; a failure or a cancel: IDLE, as fridge peering's exit.
    -> a sentence for the Done notice ("" when none). Never raises."""
    hold = getattr(engine, "_meal_hold", None)
    engine._meal_hold = None
    if hold is None:
        return ""
    try:
        if not ok or ctx.cancelled():
            log.info("  [meal_mode] the base at the action's end: %s", hold.release("idle"))
            return ""
        return hand_back(hold, ui, ctx)
    except Exception as e:  # noqa: BLE001
        log.warning("  [meal_mode] the base not let go cleanly (%s: %s)", type(e).__name__, e)
        return ""


__all__ = ["Choice", "Got", "Hold", "NodeStick", "BaseHold", "end_meal", "hand_back", "wait_centred", "S", "SELECT",
           "CONFIRM", "EXIT", "Event", "LEFT", "RIGHT", "UP", "DOWN"]
