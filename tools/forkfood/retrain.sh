#!/bin/bash
# Retrain food_check.nn with the crops logged at the robot (food_check.log_crops), in one command, on a GPU box that
# already holds the synthetic set (build_dataset.py's data.npz) and real_labels.json:
#   tools/forkfood/retrain.sh OUT_DIR SYNTH_NPZ REAL_LABELS_JSON TEST_MEALS MEAL_RUN_DIR...
# Labels the meals from the engine's steps (fork_crops_labels.py; the last TEST_MEALS meals test-only), trains on
# the synthetic set plus the logged train-split crops, scores every real test crop per look (delivery split by a face
# seen or not), and exports OUT_DIR/forkfood.onnx (checked through cv2.dnn). Copy it to rammp_feeding/models/ only if
# OUT_DIR/result.json's delivery-look margin is clearly positive on real crops.
set -euo pipefail
out=$1; synth=$2; real=$3; ntest=$4; shift 4
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
python3 "$here/fork_crops_labels.py" "$@" --out "$out/logged_labels.json" --test-meals "$ntest"
PYTHONPATH="$here" python3 "$here/train.py" --data "$synth" --real "$real" --crops-labels "$out/logged_labels.json" \
    --out "$out" --epochs 15
PYTHONPATH="$here" python3 "$here/export_onnx.py" --ckpt "$out/best.pt" --out "$out/forkfood.onnx" --check "$synth"
