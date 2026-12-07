"""The campaign's layouts: the robot's failing layouts as fixed seeds, then random ones over what the site can hold.

    python3 tests/campaign/layouts.py OUT_DIR N [--seed S] [--flow meal] [--state DIR] [--curobo PATH]

Ranges (Snorlax, 2026-12-04..07 site facts): the table 0.153..0.178 over arm_mount (touched 0.145/0.153, read 0.168,
0.176-0.178 by the wrist); the holder's rim 0.1228 over the table (CAD/robot); the holder anywhere the user could put
it on the table's near half, x 0.50..0.70, y -0.04..0.18, its long side 80..100 deg; the bowl x 0.42..0.62, y
-0.26..-0.06, at least 0.13 m from the holder (the block and the bowl's rim do not overlap); the seated mouth
(-0.229, -0.268, 0.739) +-4 cm; the bowl's first reading from the tapped container (selection) or where it is laid
(site), which moves the scoop's end 20 mm; the poke stopped in the food 0..10 mm above the floor bound; pieces 20..35
mm tall, within the bowl's inner 35 mm."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

STATE = "/w/robot-config-1207/feeding_state"
CUROBO = "/config/robot/curobo/planner.yaml"
MOUTH = (-0.229, -0.268, 0.739)

FIXED = [
    # 2026-12-07 15:31: swing start in the padded fork_stand (3 mm); bowl and table as the wrist read them
    dict(name="f1_1531", table_z=0.168, bowl=[0.5464, -0.1263], holder=[0.5720, 0.1500], holder_long_deg=90.0,
         mouth=[-0.2215, -0.2888, 0.7284], seen=dict(table_z=0.17759, bowl_top_z=0.224, rim_radius_m=0.041),
         layer=dict(bowl=dict(floor_above_table_m=0.0171), fakes=dict(piece_height_m=0.034))),
    # 15:07: the same, the bowl 5 cm nearer the holder
    dict(name="f1_1507", table_z=0.168, bowl=[0.537, -0.073], holder=[0.5524, 0.1413], holder_long_deg=93.0,
         holder_rim_above_table_m=0.1206, mouth=[-0.2215, -0.2888, 0.7284],
         seen=dict(table_z=0.176, bowl_top_z=0.224, rim_radius_m=0.051),
         pieces=[[0.5386, -0.0717], [0.545, -0.08], [0.53, -0.065], [0.54, -0.09]],
         layer=dict(bowl=dict(floor_above_table_m=0.0188), fakes=dict(piece_height_m=0.034))),
    # 05:53: the holder at x 0.678 (the reach pre-check's case)
    dict(name="f2_0553", table_z=0.168, bowl=[0.55, -0.15], holder=[0.678, 0.02], holder_long_deg=90.0,
         mouth=list(MOUTH)),
    # the taped spots (placement study 2026-12-06)
    dict(name="tape", table_z=0.168, bowl=[0.48, -0.18], holder=[0.59, 0.01], holder_long_deg=90.0, mouth=list(MOUTH)),
]


ZONE = False      # --zone: only the recommended placement (holder x 0.50-0.60; no bowl past x 0.54 below y -0.23;
                  # the handle turned -25..+5 deg)


def sample(rng) -> dict:
    while True:
        holder = [rng.uniform(0.50, 0.60 if ZONE else 0.70), rng.uniform(-0.04, 0.18)]
        bowl = [rng.uniform(0.42, 0.62), rng.uniform(-0.26, -0.06)]
        if ZONE and bowl[0] > 0.54 and bowl[1] < -0.23:
            continue
        if math.dist(holder, bowl) >= 0.13:
            break
    t = rng.uniform(0.153, 0.178)
    r = 0.055
    floor = rng.uniform(0.005, 0.02)
    pieces = []
    for _ in range(5):
        a, d = rng.uniform(0, 2 * math.pi), rng.uniform(0, r - 0.02)
        pieces.append([round(bowl[0] + d * math.cos(a), 4), round(bowl[1] + d * math.sin(a), 4)])
    return dict(table_z=round(t, 4), bowl=[round(v, 4) for v in bowl], holder=[round(v, 4) for v in holder],
                holder_long_deg=round(rng.uniform(80, 100), 1),
                mouth=[round(m + rng.uniform(-0.04, 0.04), 4) for m in MOUTH],
                seen=dict(table_z=round(t + rng.uniform(0.0, 0.01), 4)),
                bowl_source=str(rng.choice(["selection", "site"])), pieces=pieces,
                layer=dict(bowl=dict(floor_above_table_m=round(floor, 4)),
                           fakes=dict(piece_height_m=round(rng.uniform(0.02, 0.035), 4))))


DRINK_FIXED = [
    # 2026-12-07 15:34: give_sip's swing to drink_deliver, IK_FAIL at the goal (the stand grown by the cup's reach)
    dict(name="d5_1534", table_z=0.168, holder=[0.572, 0.150], holder_long_deg=90.0, handle_p=[0.50769, 0.46477, 0.26567],
         handle_yaw_deg=-1.4, mouth=[-0.2215, -0.2888, 0.7284]),
    # the night before (06:20-06:28): the holder at (0.584, 0.016)
    dict(name="d4_0628", table_z=0.168, holder=[0.584, 0.016], holder_long_deg=90.0, handle_p=[0.50769, 0.46477, 0.26567],
         handle_yaw_deg=-1.4, mouth=list(MOUTH)),
    # the taped holder, the cup where it stood at 15:34
    dict(name="d_tape", table_z=0.168, holder=[0.59, 0.01], holder_long_deg=90.0, handle_p=[0.50769, 0.46477, 0.26567],
         handle_yaw_deg=0.0, mouth=list(MOUTH)),
]


def sample_drink(rng) -> dict:
    """The cup on the arm's left (+y) as on Snorlax, its handle toward the arm (+-25 deg); the holder as for a meal,
    the cup's axis at least 0.12 m from the holder's opening."""
    while True:
        t = rng.uniform(0.153, 0.178)
        hp = [rng.uniform(0.45, 0.62), rng.uniform(0.25, 0.50)]
        yaw = rng.uniform(-25, 5 if ZONE else 25)
        a = math.radians(yaw)
        axis = [hp[0] + 0.0853 * math.sin(a), hp[1] - 0.0853 * math.cos(a)]   # (the handle's y = out x up; axis = p - 0.0853 y)
        holder = [rng.uniform(0.50, 0.60 if ZONE else 0.70), rng.uniform(-0.04, 0.18)]
        if math.dist(axis, holder) >= 0.12:
            break
    return dict(table_z=round(t, 4), holder=[round(v, 4) for v in holder], holder_long_deg=round(rng.uniform(80, 100), 1),
                handle_p=[round(hp[0], 4), round(hp[1], 4), round(t + 0.0977, 4)], handle_yaw_deg=round(yaw, 1),
                mouth=[round(m + rng.uniform(-0.04, 0.04), 4) for m in MOUTH])


def sample_both(rng) -> dict:
    """A meal's layout and a cup on the same table (chain.py): the cup's axis at least 0.12 m from the holder."""
    while True:
        lay = sample(rng)
        hp = [rng.uniform(0.45, 0.62), rng.uniform(0.25, 0.50)]
        yaw = rng.uniform(-25, 5 if ZONE else 25)
        a = math.radians(yaw)
        axis = [hp[0] + 0.0853 * math.sin(a), hp[1] - 0.0853 * math.cos(a)]
        if math.dist(axis, lay["holder"]) >= 0.12:
            break
    lay.update(handle_p=[round(hp[0], 4), round(hp[1], 4), round(lay["table_z"] + 0.0977, 4)],
               handle_yaw_deg=round(yaw, 1))
    return lay


STOP_LABELS = [   # (a meal's moves, as Snorlax logged them 2026-12-07: the fork's pick, the bite, the delivery)
    "^to fork_look$", "^over the fork$", "^into the opening$", "^lift the fork$", "^to feeding_start$",
    "^to look at the bowl$", "^to food_detect_start$", "^the wiggle, the empty fork$", "^OVER$", "^poke$", "^rise$",
    "^the wiggle, food on the fork", "^scoop$", "^level above the bowl$", "^lift$", "^swing to the user$", "^approach$",
    "^back to the delivery look$", "^back to food_detect_start$"]


DRINK_STOP_LABELS = [   # (pick_up_drink's and give_sip's moves, as the drink campaign logged them)
    "^to drink_gaze$", "^above in front of the handle$", "^down in front of the handle$", "^toward the handle$",
    "^into the handle$", "^lift the cup$", "^to drink_hold$", "^to drink_deliver$", "^approach$", "^back to drink_deliver$",
    "^back to drink_hold$", "^over where the cup stood$", "^set the cup down$", "^back out of the handle$",
    "^up from the cup$"]


def stop_spec(rng, drink: bool = False) -> dict:
    """Stop pressed at a random moment of a meal: a move from STOP_LABELS (its first or second time), a fraction along it
    (1.0: just after it ends -- at the mouth after the approach, half the time)."""
    label = str(rng.choice(DRINK_STOP_LABELS if drink else STOP_LABELS))
    frac = 1.0 if label == "^approach$" and rng.random() < 0.5 else round(float(rng.uniform(0.05, 1.0)), 3)
    nth = 1 if drink or "fork" in label or "feeding_start" in label or "look at the bowl" in label else int(
        rng.integers(1, 3))
    return dict(label=label, nth=nth, frac=frac)


def main() -> int:
    out, n = Path(sys.argv[1]), int(sys.argv[2])
    arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d  # noqa: E731
    rng = np.random.default_rng(int(arg("--seed", "7")))
    out.mkdir(parents=True, exist_ok=True)
    base = dict(state=arg("--state", STATE), curobo=arg("--curobo", CUROBO), flow=arg("--flow", "meal"), bites=3,
                holder_rim_above_table_m=0.1228, start_jitter_deg=0.5)
    drink = "--drink" in sys.argv
    global ZONE
    ZONE = "--zone" in sys.argv
    fixed = [] if "--no-fixed" in sys.argv else DRINK_FIXED if drink else FIXED
    if drink:
        base.update(flow=arg("--flow", "pick+sip+down"), start_jitter_deg=0.3)
    both = "--chain" in sys.argv
    if both:
        fixed = []
        base.update(chain=arg("--chain", ""), start_jitter_deg=0.0)
    stop = "--stop" in sys.argv                         # (Stop at a random moment, then finish_feeding / put_down_drink)
    if stop:
        fixed = []
        base.update(flow=arg("--flow", "pick+sip+putdown_from_hold" if drink else "meal+finish"))
    for k, lay in enumerate(fixed + [(sample_both if both else sample_drink if drink else sample)(rng)
                                     for _ in range(n)]):
        if stop:
            lay["stop"] = stop_spec(rng, drink)
        lay = dict(base, **lay, seed=k)
        lay.setdefault("name", ("c%04d" if both else "d%04d" if drink else "r%04d") % k)
        (out / ("%s.json" % lay["name"])).write_text(json.dumps(lay))
    return 0


if __name__ == "__main__":
    sys.exit(main())
