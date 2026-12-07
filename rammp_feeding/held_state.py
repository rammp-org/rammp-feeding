"""What the gripper holds: the orchestrator's world state (gripper.holding, and its object's perception_class) checked
against the fingers' live reading. The one answer both engines use (feeding's start_meal and finish_feeding, drinking's
pick_up_drink, give_sip and put_down_drink), before every action that depends on it, and (read-only) at activate. Nothing
here reads an engine's own file to decide what is in the gripper ("any statefulness needs to be in the orchestrator"): on
Snorlax 2026-12-07 a person took the fork out of the fingers by hand, the fingers read 1.00 against the hold's 0.60, and
utensil_state.json still said holding -- drinking then refused pick_up_drink twice, and the flag outlived node and
orchestrator restarts because it was a file.

Writes to the orchestrator: only through an action's ctx (check()), never at activate or registration, and never from
the fingers alone. The orchestrator auto-selects whatever gripper.holding names (with no Deselect), so a wrong write takes
over every other task's screen; other engines (the fridge hook, grab_container, microwave, box opening) hold things at
arbitrary finger openings, so a finger reading in our band is no evidence the object is ours. Dec 7 on Snorlax: images
that re-reported from the fingers at the registration heartbeat put drinking's put_down_drink on the fridge task's screen.

What the orchestrator says (said()): /rammp_orchestrator/get_world_state (GetWorldState: an empty request, the snapshot as
JSON) waited at most held_state.timeout_s; slow or not served, the activate's snapshot (rammp_feeding.selection.kept());
neither: unknown -- never a guess.

What the fingers say (fingers()), 0 open .. 1 closed:
  empty    at or past closed_min (the fingers closed on nothing: gripper_closed 0.9 less lock_margin), or at or under
           open_max (opened fully: nothing stopped them)
  fork     within fork_tol of where the hold put them (utensil_state.json held_meal_at, else held_at; else fork_at)
  cup      within cup_stop (drinking.grasp.seat's seated band, widened as a carried cup creeps open)
  either   in both bands; unclear: in neither; unread: none served

mine: what this engine process itself picked up, in this process's lifetime, and has not let go (feeding: fork.picked(),
set by the pick's hold; drinking: the pick's success) -- in memory only, gone with the process.

decide() -- the table:
  the orchestrator says another engine's object   kept, whatever the fingers read; nothing written
  fingers unread                 the orchestrator's word, as said; nothing written
  fingers empty                  nothing held: "holds nothing" written only where the orchestrator said our fork or cup
                                 (never another engine's object); the user told (tell) where ours was said or believed
  the orchestrator says fork/cup, the fingers agree   that; nothing written
  the orchestrator says fork/cup, the fingers at another stop (or unclear)   refused: they disagree
  the orchestrator says nothing (or cannot be asked), the fingers at mine's stop   mine; where it said nothing (it lost
                                 it: restarted), re-reported -- mine's ObjectRecord and gripper.holding, once
  the orchestrator says nothing, the fingers not empty, nothing of ours picked here   refused, nothing written
                                 (no_record: something may be in the gripper; a put-back says there is no record of it)
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Optional

log = logging.getLogger("rammp")

FORK, CUP, OTHER, NOTHING, UNKNOWN = "fork", "cup", "other", "nothing", "unknown"
FORK_CLASS = "fork"                                    # the object feeding creates for its fork (engine.py, issue #8)
CUP_CLASS = "drink cup"                                # perception's label for a cup or mug (rammp_drinking)
CUP_CLASSES = ("drink cup", "cup", "mug")
WORDS = {FORK: "the fork", CUP: "the cup", OTHER: "something"}
# held_state's defaults (config/rammp.yaml's held_state: the same values): an older config file without the section
DEFAULTS = dict(use=True, service="/rammp_orchestrator/get_world_state", timeout_s=0.5, closed_min=0.85, open_max=0.05,
                fork_tol=0.05, fork_at=0.60, cup_stop=[0.44, 0.56], fingers_max_age_s=1.0)
# what to do, said on the screen once the fingers read empty where the orchestrator (or the engine) said held
TELL = {FORK: "The fork is not in the gripper. Put it back in its holder: the next meal looks for it there.",
        CUP: "The cup is not in the gripper. Put it back on the table: the next drink looks for it there.",
        OTHER: "The gripper is empty: it was said to be holding something, and that is now cleared."}


def C(key: str):
    """held_state.<key>, else its default (DEFAULTS)."""
    from rammp_feeding.config import cfg
    try:
        v = cfg.get("held_state." + key, None)
    except Exception:  # noqa: BLE001                   (no config loaded: the defaults)
        v = None
    return DEFAULTS[key] if v is None else v


def on() -> bool:
    return bool(C("use"))


# ------------------------------------------------------------------ what the orchestrator says
@dataclass
class Said:
    """The orchestrator's gripper.holding: kind (fork / cup / other / nothing / unknown), its instance_id, and where it
    came from (get_world_state / the activate's snapshot / none)."""
    kind: str
    instance_id: Optional[str] = None
    source: str = "none"


def kind_of(perception_class: str | None) -> str:
    if perception_class == FORK_CLASS:
        return FORK
    if perception_class in CUP_CLASSES:
        return CUP
    return OTHER


def parse(world: dict, source: str) -> Said:
    """A world-state snapshot (dict: dataclasses.asdict of the orchestrator's WorldState) -> Said. A held id with no
    ObjectRecord, or one of a class not ours (box opening's "<id>:lid"), is OTHER."""
    held = (world.get("gripper") or {}).get("holding")
    if not held:
        return Said(NOTHING, None, source)
    record = (world.get("objects") or {}).get(held) or {}
    return Said(kind_of(record.get("perception_class")), str(held), source)


def said(fetch: Callable[[], Optional[str]] | None = None, snapshot: dict | None = None) -> Said:
    """What the orchestrator says now: fetch() (get_world_state's snapshot_json; None when slow or not served), else
    snapshot (the activate's world state; None or {} when there is none), else UNKNOWN."""
    text = None
    if fetch is not None:
        try:
            text = fetch()
        except Exception as e:  # noqa: BLE001
            log.info("  held state: get_world_state failed (%s: %s)", type(e).__name__, e)
    if text:
        try:
            return parse(json.loads(text), "get_world_state")
        except (ValueError, AttributeError) as e:
            log.warning("  held state: get_world_state's snapshot unreadable (%s)", e)
    if snapshot and "gripper" in snapshot:
        return parse(snapshot, "activate snapshot")
    return Said(UNKNOWN, None, "none")


def kept_snapshot() -> dict:
    """The activate's world state, as rammp_feeding.selection kept it ({} without one)."""
    from rammp_feeding import selection
    return (selection.kept() or {}).get("world") or {}


# ------------------------------------------------------------------ what the fingers say
def fork_ref() -> float:
    """Where the fork's hold puts the fingers: the last pick's (utensil_state.json held_meal_at, else held_at -- a
    measured value, not whether the fork is held), else held_state.fork_at."""
    try:
        from rammp_feeding import fork
        s = fork.state()
        ref = s.get("held_meal_at", s.get("held_at"))
        if ref is not None:
            return float(ref)
    except Exception:  # noqa: BLE001
        pass
    return float(C("fork_at"))


def fingers(at: float | None, ref: float | None = None) -> str:
    """empty / fork / cup / either / unclear / unread for a reading at (0 open .. 1 closed; None: not served)."""
    if at is None:
        return "unread"
    at = float(at)
    if at >= float(C("closed_min")) or at <= float(C("open_max")):
        return "empty"
    ref = fork_ref() if ref is None else float(ref)
    is_fork = abs(at - ref) <= float(C("fork_tol"))
    lo, hi = (float(v) for v in C("cup_stop"))
    is_cup = lo <= at <= hi
    return "either" if is_fork and is_cup else FORK if is_fork else CUP if is_cup else "unclear"


# ------------------------------------------------------------------ the decision
@dataclass
class Verdict:
    """What the gripper holds (kind: fork / cup / other / nothing / unknown; instance_id where known), and what to do
    about it: writes (("object", id, perception_class) and/or ("holding", id or None), in order) for the orchestrator;
    tell -- what to say on the screen (the fingers empty where something was said held); refuse -- non-empty: what is
    in the gripper cannot be told, the action refused with this. why: one line for the log."""
    kind: str
    instance_id: Optional[str]
    said: Said
    at: Optional[float]
    fingers: str
    writes: list = field(default_factory=list)
    tell: str = ""
    refuse: str = ""
    why: str = ""
    no_record: bool = False                            # refused: nothing said held, nothing of ours picked here

    @property
    def known(self) -> bool:
        return self.kind != UNKNOWN and not self.refuse


def _fresh_id(kind: str) -> str:
    return "%s_%s" % ("fork" if kind == FORK else "cup", uuid.uuid4().hex[:8])


def decide(s: Said, at: float | None, ref: float | None = None, mine: str | None = None,
           mine_id: str | None = None, believed: str | None = None) -> Verdict:
    """The table (module docstring). s: what the orchestrator says; at: the fingers' reading; ref: the fork's hold
    stop (None: fork_ref()); mine: what this process itself picked and holds (FORK / CUP / None), mine_id its world-state
    id (None: a fresh one); believed: what the calling engine last had held (FORK / CUP / None), only so the user is
    told when the fingers read empty."""
    f = fingers(at, ref)
    v = Verdict(s.kind, s.instance_id, s, None if at is None else float(at), f)
    reading = "?" if at is None else "%.2f" % float(at)
    if s.kind == OTHER:                                # (another engine's object: its stop is not ours to know)
        v.why = "the orchestrator says %s (not ours), the fingers at %s: kept" % (s.instance_id, reading)
        return v
    if f == "unread":
        v.why = "the fingers not read: the orchestrator's word (%s, %s)" % (s.kind, s.source)
        return v
    if f == "empty":
        v.kind, v.instance_id = NOTHING, None
        if s.kind in (FORK, CUP):                      # (ours only: never another engine's object)
            v.writes = [("holding", None)]
        was = s.kind if s.kind in (FORK, CUP) else mine if mine in (FORK, CUP) else \
            believed if believed in (FORK, CUP) else None
        v.tell = TELL[was] if was else ""
        v.why = "the fingers at %s: closed on nothing (the orchestrator said %s%s)" % (
            reading, s.kind, "" if not s.instance_id else " " + s.instance_id)
        return v
    if s.kind in (FORK, CUP):
        if f in (s.kind, "either"):
            v.why = "the orchestrator and the fingers (%s) agree: %s" % (reading, s.kind)
            return v
        v.refuse = ("the orchestrator has %s (%s) in the gripper, but the fingers are at %s, %s -- check what is "
                    "in the gripper" % (WORDS[s.kind], s.instance_id, reading,
                                        "the %s's stop" % f if f in (FORK, CUP) else "not at its stop"))
        v.why = v.refuse
        return v
    # the orchestrator says nothing, or cannot be asked: only what this process itself picked
    if mine in (FORK, CUP) and f in (mine, "either"):
        v.kind = mine
        v.instance_id = mine_id or _fresh_id(mine)
        if s.kind == NOTHING:                          # (it lost it: restarted)
            v.writes = [("object", v.instance_id, FORK_CLASS if mine == FORK else CUP_CLASS),
                        ("holding", v.instance_id)]
        v.why = "picked by this process, the fingers at %s, %s's stop; the orchestrator said %s (%s): %s" % (
            reading, WORDS[mine], s.kind, s.source, "re-reported as " + v.instance_id if v.writes else "not written")
        return v
    v.kind, v.no_record = UNKNOWN, mine is None
    v.refuse = ("the fingers are at %s, not closed -- something may be in the gripper (the orchestrator says %s%s); "
                "take it out by hand, or close the gripper if it is empty" % (
                    reading, s.kind, "" if mine is None else ", and they are not at %s's stop" % WORDS[mine]))
    v.why = v.refuse
    return v


def apply(v: Verdict, writer) -> bool:
    """v's writes through writer (update_object(id, perception_class=...), write_world_state(gripper=...): an action's
    ctx, or Orchestrator below); True when there were none or every one went. Never raises."""
    if not v.writes or writer is None:
        return not v.writes
    ok = True
    for w in v.writes:
        try:
            if w[0] == "object":
                ok = writer.update_object(w[1], perception_class=w[2]) is not False and ok
            else:
                ok = writer.write_world_state(gripper={"holding": w[1]}) is not False and ok
        except Exception as e:  # noqa: BLE001        (the decision stands; the next check writes again)
            log.warning("  held state: %s not written (%s: %s)", w, type(e).__name__, e)
            ok = False
    log.info("  world state: %s", "; ".join("%s %s" % (w[0], w[1:]) for w in v.writes))
    return ok


def check(fetch, read, writer=None, snapshot: dict | None = None, ref: float | None = None, mine: str | None = None,
          mine_id: str | None = None, believed: str | None = None, where: str = "") -> Verdict:
    """said() + the fingers (read(): their position, None not served) + decide() + apply(): the one call before an
    action, its writes through writer (the action's ctx -- the only place anything is written). Each check an event
    (held_state) and a log line."""
    s = said(fetch, snapshot)
    try:
        at = read() if read is not None else None
    except Exception:  # noqa: BLE001
        at = None
    v = decide(s, at, ref, mine, mine_id, believed)
    log.info("  held state%s: %s -> %s%s", " " + where if where else "", v.why, v.kind,
             " (refused)" if v.refuse else "")
    try:
        from rammp_feeding import record
        record.event("held_state", where=where, said=s.kind, said_id=s.instance_id, source=s.source, at=v.at,
                     fingers=v.fingers, kind=v.kind, instance_id=v.instance_id, writes=[list(w) for w in v.writes],
                     refused=bool(v.refuse))
    except Exception:  # noqa: BLE001
        pass
    apply(v, writer)
    return v


def at_activate(world_state: dict, read, mine: str | None = None, mine_id: str | None = None) -> tuple[dict, str]:
    """availability()'s world state as decide() has it against the fingers (read(): their position; None not served),
    for this engine's offers only -- read-only: nothing is written to the orchestrator here (the action that runs
    writes, and says so). Returns that world state (gripper.holding as the verdict says) and why nothing can be offered
    that needs the gripper empty ("" when it can be told). The fingers not read, or not known: the world state as given.
    Never raises."""
    try:
        v = decide(said(None, world_state), read() if read is not None else None, mine=mine, mine_id=mine_id)
        if v.refuse or v.kind == UNKNOWN or v.fingers == "unread":
            return world_state, v.refuse
        w = dict(world_state, gripper=dict(world_state.get("gripper") or {}, holding=v.instance_id))
        if v.kind in (FORK, CUP) and v.instance_id not in (w.get("objects") or {}):
            w["objects"] = dict(w.get("objects") or {},
                                **{v.instance_id: {"perception_class": FORK_CLASS if v.kind == FORK else CUP_CLASS}})
        return w, ""
    except Exception as e:  # noqa: BLE001                (availability() never fails on it)
        log.warning("  held state at activate: not checked (%s: %s)", type(e).__name__, e)
        return world_state, ""


# ------------------------------------------------------------------ ROS: the orchestrator and the fingers on a node
class Orchestrator:
    """get_world_state, read-only (fetch, blocking: from an action's thread), on the engine's node. Nothing is written
    through it: writes go only through an action's ctx. The service type from rammp_orchestrator_interfaces (rammp-base
    2.4.0-jp6); an image without GetWorldState: fetch() None."""

    def __init__(self, node, group=None):
        self.node, self.group = node, group
        self._clients = {}

    def _client(self, name: str):
        if name not in self._clients:
            from rammp_orchestrator_interfaces import srv
            t, path = {"get": ("GetWorldState", str(C("service")))}[name]
            self._clients[name] = (getattr(srv, t), self.node.create_client(getattr(srv, t), path,
                                                                             callback_group=self.group))
        return self._clients[name]

    def fetch(self, timeout_s: float | None = None) -> Optional[str]:
        timeout_s = float(C("timeout_s") if timeout_s is None else timeout_s)
        try:
            t, c = self._client("get")
        except Exception as e:  # noqa: BLE001
            log.info("  held state: no get_world_state client (%s)", e)
            return None
        if not c.service_is_ready():
            return None
        fut = c.call_async(t.Request())
        end = time.monotonic() + timeout_s
        while not fut.done():
            if time.monotonic() > end:
                fut.cancel()
                log.info("  held state: get_world_state slow (over %.2f s): the activate's snapshot", timeout_s)
                return None
            time.sleep(0.01)
        r = fut.result()
        return None if r is None else r.snapshot_json


class Fingers:
    """The arm node's /gripper_state kept on the engine's node (the engine library's self.arm reads it only inside an
    action): read() the latest position, None when none came within held_state.fingers_max_age_s or the gripper is not
    present."""

    def __init__(self, node, group=None):
        from rammp_arm_interfaces.msg import GripperState
        from rclpy.qos import qos_profile_sensor_data
        self._lock, self._last = threading.Lock(), None
        node.create_subscription(GripperState, "/gripper_state", self._on, qos_profile_sensor_data,
                                 callback_group=group)

    def _on(self, m) -> None:
        with self._lock:
            self._last = (float(m.position), bool(m.present), time.monotonic())

    def read(self) -> Optional[float]:
        with self._lock:
            last = self._last
        if last is None or not last[1] or time.monotonic() - last[2] > float(C("fingers_max_age_s")):
            return None
        return last[0]
