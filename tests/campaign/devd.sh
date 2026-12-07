#!/usr/bin/env bash
# dev.sh FEEDING_DIR LAYOUT TAG: one run, its summary and the tail of its log
cd ${TRAJ:-$HOME/traj}; L=$2; n=$(basename $L .json)_$3
docker run --rm --gpus all --network none --cpus 3 --memory 6g -v ${TRAJ:-$HOME/traj}:/w -v ${TRAJ:-$HOME/traj}/robot-config-1207/gen_1_5:/config/robot:ro -v ${CACHE_VOL:-curobo_cache}:/root/.cache -e DRINKING_SRC=/w/$DRK -e PYTHONPATH=/w/RAMMP-CuRobo/core -e CAPABILITY_UI_WORDING=/w/vendor/capability_ui_wording.py -e PYTHONDONTWRITEBYTECODE=1 --entrypoint python3 rammp-curobo-test:x86-sm86 -W ignore /w/$1/tests/campaign/harness_drink.py /w/$L /w/out/$n.json > out/$n.log 2>&1
grep -v "Warp\|Converting" out/$n.log | tail -${4:-15}
python3 campaign/show.py out/$n.json
