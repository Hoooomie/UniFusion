#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../../../.."
out=runs/vif_m3fd/patch160-scratch-10000-seed0/extended
unset LD_LIBRARY_PATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID IQA_MEMORY_GIB=35
export PYTHONPATH="/tmp/unifusion-zhx-iqa-isolated:$PWD:$PWD/experiments/vif_m3fd:$PWD/Metric"
run() {
    local label=$1 device=$2
    shift 2
    CUDA_VISIBLE_DEVICES="$device" .venv-unifusion/bin/python "$@" > "$out/$label.log" 2>&1
    echo "$?" > "$out/$label.status"
}
run eva0 0 "$out/eva-shard.py" 0 2 &
run eva1 1 "$out/eva-shard.py" 1 2 &
run maniqa0 2 "$out/maniqa-shard.py" maniqa 0 2 &
run maniqa1 3 "$out/maniqa-shard.py" maniqa 1 2 &
run lpips 4 "$out/perceptual-gpu.py" lpips &
run musiq 5 "$out/perceptual-gpu.py" musiq &
(run map "" "$out/map.py"; if [[ $(cat "$out/map.status") == 0 ]]; then run auc "" "$out/presence-auc.py"; fi) &
run conventional "" "$out/conventional.py" &
wait
