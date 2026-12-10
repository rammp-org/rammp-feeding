#!/usr/bin/env bash
# Fast offline verification for rammp_feeding (no arm or ROS required).
# Runs unit test suites in parallel, followed by representative end-to-end offline scenarios.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
JOBS=${JOBS:-6}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

run_job() {
  local id="$1"; shift
  local label="$1"; shift
  local log="$TMP/$id.log"
  local t0=$SECONDS
  "$@" < /dev/null >"$log" 2>&1
  local rc=$?
  local dt=$((SECONDS - t0))
  if [ $rc -eq 0 ]; then
    printf "  PASS (%2ds) %s\n" "$dt" "$label"
  else
    printf "  FAIL (%2ds) %s (rc=%d)\n" "$dt" "$label" "$rc"
    tail -n 30 "$log" | sed 's/^/    /'
    echo 1 > "$TMP/$id.fail"
  fi
}

pids=()
queue() {
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 0.1; done
  run_job "$@" &
  pids+=($!)
}

echo "== unit tests (parallel, jobs=$JOBS)"
n=0
for t in \
  tests/unit_test.py \
  tests/unit_collision_fixes.py \
  tests/unit_force.py \
  tests/unit_motion.py \
  tests/unit_fork_floor.py \
  tests/unit_spline.py \
  tests/unit_kit.py \
  tests/unit_precheck.py \
  tests/unit_ui_goal.py \
  tests/unit_bowl_mask.py \
  tests/unit_engine.py \
  tests/unit_food_check.py \
  tests/unit_no_scoop_and_seeds.py \
  tests/unit_world_via.py \
  tests/unit_ui_text.py \
  tests/unit_reply_retry.py \
  tests/unit_blue_rim.py \
  tests/unit_meal.py \
  tests/unit_meal_ui.py \
  tests/unit_fork_finder.py \
  tests/unit_fork_put_back.py \
  tests/unit_meal_motion.py \
  tests/unit_aimed_look.py; do
  n=$((n + 1))
  queue "u$n" "$t" "$PY" -W ignore "$t"
done
for t in \
  tests/unit_poke.py \
  tests/unit_reach.py \
  tests/unit_wrist_view.py \
  tests/unit_fresh_bowl.py \
  tests/unit_selection.py \
  tests/unit_meal_look.py \
  tests/unit_rank.py; do
  n=$((n + 1))
  queue "s$n" "[snorlax] $t" env RAMMP_TEST_SITE=snorlax "$PY" -W ignore "$t"
done

echo "== offline end-to-end scenarios (parallel, jobs=$JOBS)"
queue "e1" "bite (default vertical retract)" "$PY" -W ignore tests/test_bite.py
queue "e2" "bite (--force --motion)" "$PY" -W ignore tests/test_bite.py --force --motion
queue "e3" "bite (--fakes)" "$PY" -W ignore tests/test_bite.py --fakes
queue "e4" "bite (out of reach --expect 8)" "$PY" -W ignore tests/test_bite.py --user-offset -1.0,0,0 --expect 8
queue "e5" "bite (update_scene + spline)" env RAMMP_TEST_SET=planner.world_via=update_scene,motion.spline.use=true "$PY" -W ignore tests/test_bite.py
queue "e6" "bite (file fallback)" env RAMMP_TEST_SET=planner.world_via=file "$PY" -W ignore tests/test_bite.py
queue "e7" "fork round (--force --motion --precheck --outline)" "$PY" -W ignore tests/test_fork.py --force --motion --precheck --outline
queue "e8" "fork round (--put-empty refusal)" "$PY" -W ignore tests/test_fork.py --put-empty
queue "e9" "fork round [tilt30] (--top --blue --outline)" env RAMMP_TEST_SITE=tilt30 "$PY" -W ignore tests/test_fork.py --top --blue --outline

for p in "${pids[@]}"; do wait "$p"; done

if ls "$TMP"/*.fail >/dev/null 2>&1; then
  echo "OFFLINE FAILED"
  exit 1
fi
echo "OFFLINE OK"
