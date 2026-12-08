#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../../../.."
out=runs/vif_m3fd/patch160-scratch-10000-seed0/extended
unset LD_LIBRARY_PATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID IQA_MEMORY_GIB=35
export PYTHONPATH="/tmp/unifusion-zhx-iqa-isolated:$PWD/runs/reward-gradient/runtime:$PWD:$PWD/experiments/vif_m3fd:$PWD/Metric:$PWD/$out/python-deps"
label=$1
device=$2
shift 2
CUDA_VISIBLE_DEVICES="$device" .venv-unifusion/bin/python "$@" > "$out/$label.log" 2>&1
status=$?
echo "$status" > "$out/$label.status"
exit "$status"
