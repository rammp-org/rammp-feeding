#!/usr/bin/env bash
# batch.sh CODE_DIR LAYOUT_DIR TAG [PARALLEL]: every layout in LAYOUT_DIR through the harness, each in its own
# container (GPU, no network), PARALLEL at once; results in $TRAJ/out/TAG/<layout>.json (+ .runlog.txt, .log).
# $TRAJ (default ~/traj) holds the code trees, RAMMP-CuRobo/ (its core on PYTHONPATH), robot-config-1207/gen_1_5
# (the robot's curobo/ folder, read-only), vendor/capability_ui_wording.py and the layout dirs (layouts.py). Containers
# are named $NAME_PREFIX-camp-TAG-<layout>; cuRobo's kernel cache is the volume $CACHE_VOL.
set -u
cd ${TRAJ:-$HOME/traj}; C=$1; L=$2; TAG=$3; P=${4:-4}
mkdir -p out/$TAG
t0=$(date +%s)
ls $L/*.json | xargs -P $P -I{} bash -c '
  n=$(basename {} .json); o=out/'$TAG'/$n
  [ -s $o.json ] && exit 0
  timeout 600 docker run --rm --name ${NAME_PREFIX:-campaign}-camp-'$TAG'-$n --gpus all --network none --cpus 3 --memory 6g \
    -v ${TRAJ:-$HOME/traj}:/w -v ${TRAJ:-$HOME/traj}/robot-config-1207/gen_1_5:/config/robot:ro -v ${CACHE_VOL:-curobo_cache}:/root/.cache \
    -e DRINKING_SRC=/w/$DRK -e PYTHONPATH=/w/RAMMP-CuRobo/core -e CAPABILITY_UI_WORDING=/w/vendor/capability_ui_wording.py -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint python3 rammp-curobo-test:x86-sm86 -W ignore /w/'$C'/tests/campaign/harness_drink.py /w/{} /w/$o.json > $o.log 2>&1 || echo "$n rc=$?" >> out/'$TAG'/_failed.txt'
echo "TAG $TAG: $(ls out/$TAG/*.json 2>/dev/null | wc -l) results in $(( $(date +%s) - t0 )) s"
