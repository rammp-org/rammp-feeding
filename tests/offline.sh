#!/usr/bin/env bash
# Everything that runs without the arm or ROS (any machine with numpy, scipy, Pillow, PyYAML): the unit tests, the fork
# finder on real frames, the whole bite against tests/fake_robot.py for several piece and user positions, on both
# test sites (tests/fixture.py: level, and tilt30), and the fork picked up from its stand and hung back round a bite
# (both sites; a top holder on tilt30); a bite and the fork's round with the module's own fakes in place of the sensing (rammp_feeding/fakes.py),
# and with the force and motion switches on; the blue fjork finder (rammp_feeding/blue_rim.py) and the top holder's look before the
# put-back (utensil.pick.back_look, and from several looks); the fork's hold checked through a bite, and a fork slid
# off the fingers stopped before the swing (utensil.pick.held_check), the put-back refused with empty fingers; a rise
# clear of the holder before planning on (utensil.pick.home_rise_m); the plunge, scoop and lift checked before the
# plunge, the arm's wrist and gripper off the holder (acquisition.precheck: tests/unit_precheck.py), the holder's own
# outline (utensil.pick.holder_outline_m); the session kit (rammp kit: tests/unit_kit.py); the action server's replies
# re-sent until the client's reader is matched (node.reply_retry: tests/unit_reply_retry.py); the chair lined up with
# the bowl before the meal's first plunge (rammp_feeding/reach.py: tests/unit_reach.py); each meal's bowl measured fresh
# from the fork pick's look at fork_look, the laid place the fallback (perception.fork_look_bowl: tests/unit_fresh_bowl.py,
# and tilt30's fork round with the container moved from where it is laid); the container's brim read by grab_container's
# brim model at the wrist camera's look (bowl.rim_finder brim_model: tests/unit_brim.py).
# The ROS wiring: tests/test_ros.sh.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
fail=0
echo "== unit tests"; $PY -W ignore tests/unit_test.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_test.py; fail=1; }
echo "== collision injection fixes"; $PY -W ignore tests/unit_collision_fixes.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_collision_fixes.py; fail=1; }
echo "== the force switches (rammp_feeding/force.py)"; $PY -W ignore tests/unit_force.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_force.py; fail=1; }
echo "== the motion switches (re-timing, the swing to the look's joints)"; $PY -W ignore tests/unit_motion.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_motion.py; fail=1; }
echo "== off the opening's floor before the fingers open, the lift's recovery seated by torque (utensil.pick.bottomed_rise_m, recorded lifts)"; $PY -W ignore tests/unit_fork_floor.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_fork_floor.py; fail=1; }
echo "== C4 quintic B-spline trajectories (rammp_feeding/spline.py)"; $PY -W ignore tests/unit_spline.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_spline.py; fail=1; }
echo "== the guards replayed on Snorlax's records, the floor stop by torque, the zero at once on a moving baseline (rammp_feeding/guard_replay.py)"; $PY -W ignore tests/unit_guard_replay.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_guard_replay.py; fail=1; }
echo "== the session kit (presets, evaluators, calculators, the dev overlay, certify)"; $PY -W ignore tests/unit_kit.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_kit.py; fail=1; }
echo "== the check before the plunge (acquisition.precheck)"; $PY -W ignore tests/unit_precheck.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_precheck.py; fail=1; }
echo "== the look at the food tilted (workspace.overlook_tilt_deg, RAMMP_TEST_SITE=snorlax)"; RAMMP_TEST_SITE=snorlax $PY -W ignore tests/unit_tilt.py 2>&1 | tail -1 | grep -q OK || { RAMMP_TEST_SITE=snorlax $PY -W ignore tests/unit_tilt.py; fail=1; }
echo "== the look from a captured pose (workspace.overlook_from_capture, RAMMP_TEST_SITE=snorlax)"; RAMMP_TEST_SITE=snorlax $PY -W ignore tests/unit_capture_look.py 2>&1 | tail -1 | grep -q OK || { RAMMP_TEST_SITE=snorlax $PY -W ignore tests/unit_capture_look.py; fail=1; }
echo "== the poke (acquisition.sequence poke, RAMMP_TEST_SITE=snorlax)"; RAMMP_TEST_SITE=snorlax $PY -W ignore tests/unit_poke.py 2>&1 | tail -1 | grep -q OK || { RAMMP_TEST_SITE=snorlax $PY -W ignore tests/unit_poke.py; fail=1; }
echo "== the chair lined up with the bowl (rammp_feeding/reach.py, RAMMP_TEST_SITE=snorlax)"; RAMMP_TEST_SITE=snorlax $PY -W ignore tests/unit_reach.py 2>&1 | tail -1 | grep -q OK || { RAMMP_TEST_SITE=snorlax $PY -W ignore tests/unit_reach.py; fail=1; }
echo "== the line-up's panel on the screen: the UI goal's accept/execute race (Feeding._ui_on_update_response)"; $PY -W ignore tests/unit_ui_goal.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_ui_goal.py; fail=1; }
echo "== the wrist camera on the screen through the bridge's engine overlay (node.wrist_view, RAMMP_TEST_SITE=snorlax)"; RAMMP_TEST_SITE=snorlax $PY -W ignore tests/unit_wrist_view.py 2>&1 | tail -1 | grep -q OK || { RAMMP_TEST_SITE=snorlax $PY -W ignore tests/unit_wrist_view.py; fail=1; }
echo "== the bowl measured fresh at the meal's start (perception.fork_look_bowl, RAMMP_TEST_SITE=snorlax)"; RAMMP_TEST_SITE=snorlax $PY -W ignore tests/unit_fresh_bowl.py 2>&1 | tail -1 | grep -q OK || { RAMMP_TEST_SITE=snorlax $PY -W ignore tests/unit_fresh_bowl.py; fail=1; }
echo "== the bowl's first place from the tapped food container (perception.bowl_from_selection, RAMMP_TEST_SITE=snorlax)"; RAMMP_TEST_SITE=snorlax $PY -W ignore tests/unit_selection.py 2>&1 | tail -1 | grep -q OK || { RAMMP_TEST_SITE=snorlax $PY -W ignore tests/unit_selection.py; fail=1; }
echo "== which bowl mask is the bowl, and no food said only when so (perception.choose_bowl, 2026-12-06 22:31)"; $PY -W ignore tests/unit_bowl_mask.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_bowl_mask.py; fail=1; }
echo "== the container's brim by grab_container's brim model (bowl.rim_finder brim_model, rammp_feeding/brim.py)"; $PY -W ignore tests/unit_brim.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_brim.py; fail=1; }
echo "== which piece is stabbed, on 2026-12-06 frames (perception.rank, RAMMP_TEST_SITE=snorlax)"; RAMMP_TEST_SITE=snorlax $PY -W ignore tests/unit_rank.py 2>&1 | tail -1 | grep -q OK || { RAMMP_TEST_SITE=snorlax $PY -W ignore tests/unit_rank.py; fail=1; }
echo "== Snorlax's scoop against its holder (RAMMP_TEST_SITE=snorlax)"; RAMMP_TEST_SITE=snorlax $PY -W ignore tests/unit_snorlax.py 2>&1 | tail -1 | grep -q OK || { RAMMP_TEST_SITE=snorlax $PY -W ignore tests/unit_snorlax.py; fail=1; }
echo "== the engine's action results logged as they go back, its fingers' reader in the pre-check"; $PY -W ignore tests/unit_engine.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_engine.py; fail=1; }
echo "== food on the fork, from the wrist image against the meal's empty fork (rammp_feeding/food_check.py, real frames)"; $PY -W ignore tests/unit_food_check.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_food_check.py; fail=1; }
echo "== food on the fork after the pick-up, by a wiggle (rammp_feeding/fork_wiggle.py, real frames, RAMMP_TEST_SITE=snorlax)"; RAMMP_TEST_SITE=snorlax $PY -W ignore tests/unit_fork_wiggle.py 2>&1 | tail -1 | grep -q OK || { RAMMP_TEST_SITE=snorlax $PY -W ignore tests/unit_fork_wiggle.py; fail=1; }
echo "== the logged crops' labels from the engine's steps (tools/forkfood/fork_crops_labels.py)"; $PY -W ignore tests/unit_fork_crops_labels.py 2>&1 | grep '^OK$' >/dev/null || { $PY -W ignore tests/unit_fork_crops_labels.py; fail=1; }
echo "== our boxes into the planner by file or over update_scene, the same boxes (planner.world_via)"; $PY -W ignore tests/unit_world_via.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_world_via.py; fail=1; }
echo "== the panels' plain words (rammp_feeding/ui_text.py)"; $PY -W ignore tests/unit_ui_text.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_ui_text.py; fail=1; }
echo "== the fork pick's look aimed from the tracker, and its second look (utensil.pick.look_from_selection, second_look, RAMMP_TEST_SITE=snorlax)"; RAMMP_TEST_SITE=snorlax $PY -W ignore tests/unit_fork_gaze.py 2>&1 | tail -1 | grep -q OK || { RAMMP_TEST_SITE=snorlax $PY -W ignore tests/unit_fork_gaze.py; fail=1; }
echo "== the arm driver's own contact stop known here: the bite, every move and wait end on it (ros.contact_watch, 2026-12-08 02:44)"; $PY -W ignore tests/unit_contact_stop.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_contact_stop.py; fail=1; }
echo "== the action server's replies re-sent until matched (node.reply_retry)"; $PY -W ignore tests/unit_reply_retry.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_reply_retry.py; fail=1; }
echo "== the blue fjork finder (synthetic renders, three frames)"; $PY -W ignore tests/unit_blue_rim.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_blue_rim.py; fail=1; }
echo "== the fork finder on real end-on frames"; $PY -W ignore tests/unit_fork_finder.py 2>&1 | tail -1 | grep -q OK || { $PY -W ignore tests/unit_fork_finder.py; fail=1; }
for a in "" "--piece 0.03,0" "--piece -0.03,0.02" "--piece 0,-0.035" "--user-offset 0.08,0,0" "--user-offset -0.06,0.04,0.04" \
         "--user-offset 0,-0.07,-0.05" "--user-offset -0.25,0.05,0.05" "--user-offset -0.6,0,0" "--user-offset -1.0,0,0 --expect 8"; do
  printf "== bite %-38s " "$a"
  $PY tests/test_bite.py $a 2>&1 | tail -1 | tee /dev/stderr | grep -qE "GOES THROUGH|AS EXPECTED" || fail=1
done 2>&1
printf "== the fork picked up, a bite, the fork hung back "        # the level site's stand beside the bowl
$PY tests/test_fork.py 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
printf "== the same with the module's fakes (stand, food, mouth) "   # rammp_feeding/fakes.py in place of the sensing
$PY tests/test_fork.py --fakes 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
printf "== bite, the planner's boxes over update_scene         "   # planner.world_via update_scene
RAMMP_TEST_SET=planner.world_via=update_scene $PY tests/test_bite.py 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
printf "== the fork's round, the planner's boxes over update_scene "
RAMMP_TEST_SET=planner.world_via=update_scene $PY tests/test_fork.py 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
printf "== bite with the module's fakes (food, mouth)          "
$PY tests/test_bite.py --fakes 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
printf "== bite, every force switch on                     "
$PY tests/test_bite.py --force 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
printf "== the fork's round, every force switch on          "
$PY tests/test_fork.py --force 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
printf "== bite, both motion switches on                    "
$PY tests/test_bite.py --motion 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
printf "== the fork's round, both motion switches on         "
$PY tests/test_fork.py --motion 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
printf "== bite, C4 quintic B-spline trajectories on         "
RAMMP_TEST_SET=motion.spline.use=true $PY tests/test_bite.py 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
printf "== the fork's round, C4 quintic B-spline on          "
RAMMP_TEST_SET=motion.spline.use=true $PY tests/test_fork.py 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
printf "== the fork's round, its hold checked, a rise before home " # utensil.pick.held_check, home_rise_m
$PY tests/test_fork.py --held --rise 0.05 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
printf "== the fork slid off the fingers in the scoop: stopped   "
$PY tests/test_fork.py --held --lost 2>&1 | tail -1 | tee /dev/stderr | grep -q "REFUSED AS EXPECTED" || fail=1
printf "== the fork gone after the bite: the put-back refused "     # utensil.pick.held_check.put_down (default on)
$PY tests/test_fork.py --put-empty 2>&1 | tail -1 | tee /dev/stderr | grep -q "REFUSED AS EXPECTED" || fail=1
printf "== the wrist kept off the stand, checked before the plunge " # acquisition.precheck.arm_links (scoop-precheck)
$PY tests/test_fork.py --precheck --stand 0.03,0 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
printf "== tilt30, top: the gripper reaches the holder in the scoop: refused before the plunge "
RAMMP_TEST_SITE=tilt30 $PY tests/test_fork.py --top --precheck --refused 2>&1 | tail -1 | tee /dev/stderr | grep -q "REFUSED AS EXPECTED" || fail=1
printf "== the holder's outline (site-t18's), the way round not known "   # utensil.pick.holder_outline_m: its envelope
$PY tests/test_fork.py --outline 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
printf "== the holder's outline, the wrist kept off it before the plunge "   # (0.06: the fitted 2F-85 3 mm in at 0.055)
$PY tests/test_fork.py --outline --precheck --stand 0.06,0 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
printf "== tilt30, top, blue: site-t18's outline turned by its notch, grip_notch_side -y "
RAMMP_TEST_SITE=tilt30 $PY tests/test_fork.py --top --blue --outline 2>&1 | tail -1 | tee /dev/stderr | grep -q "turned by the notch.*that way round" || fail=1
printf "== the same, the holder moved before the put-back "
RAMMP_TEST_SITE=tilt30 $PY tests/test_fork.py --top --blue --outline --move 0.008,-0.006,5 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
printf "== tilt30: the fork picked up, a bite, the fork hung back "   # the stand on the 30 deg arm, the user to its right
RAMMP_TEST_SITE=tilt30 $PY tests/test_fork.py 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
for a in "-0.04,-0.03" "0.02,0.03"; do                          # the chair parked elsewhere: the first look where fork_look saw it
  printf "== tilt30, the container moved %-12s from where it is laid " "$a"
  RAMMP_TEST_SITE=tilt30 $PY tests/test_fork.py --bowl-moved $a 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
done 2>&1
printf "== tilt30, a top holder (straight up, straight back down) "
RAMMP_TEST_SITE=tilt30 $PY tests/test_fork.py --top 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
printf "== tilt30, the blue finder (a side holder)             "
RAMMP_TEST_SITE=tilt30 $PY tests/test_fork.py --blue 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
for a in "--move 0.008,-0.006,5" "--move 0.005,0.004,-3 --cad" "--move 0.006,0.003,4 --fakes"; do   # the empty holder moved
  printf "== tilt30, top, blue, the look before the put-back %-28s " "$a"
  RAMMP_TEST_SITE=tilt30 $PY tests/test_fork.py --top --blue $a 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
done 2>&1
printf "== tilt30, top, blue, the holder from 3 looks, a rise      "   # back_look.frames, home_rise_m
RAMMP_TEST_SITE=tilt30 $PY tests/test_fork.py --top --blue --looks 3 --rise 0.05 --move 0.008,-0.006,5 2>&1 | tail -1 | tee /dev/stderr | grep -q "GOES THROUGH" || fail=1
for a in "--move 0.04,0,0" "--move 0,0,20" "--gone"; do          # moved or turned too far, or not there: refused
  printf "== tilt30, top, blue, refused %-28s " "$a"
  RAMMP_TEST_SITE=tilt30 $PY tests/test_fork.py --top --blue $a 2>&1 | tail -1 | tee /dev/stderr | grep -q "REFUSED AS EXPECTED" || fail=1
done 2>&1
for a in "" "--piece 0.012,0.01" "--user-offset 0,-0.04,0.03" "--motion"; do   # the arm leaning 30 deg, the user to its right
  printf "== tilt30 bite %-31s " "$a"
  RAMMP_TEST_SITE=tilt30 $PY tests/test_bite.py $a 2>&1 | tail -1 | tee /dev/stderr | grep -qE "GOES THROUGH|AS EXPECTED" || fail=1
done 2>&1
[ $fail = 0 ] && echo "OFFLINE OK" || { echo "OFFLINE FAILED"; exit 1; }
