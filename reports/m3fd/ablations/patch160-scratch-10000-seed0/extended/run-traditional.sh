#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../../../.."
out=runs/vif_m3fd/patch160-scratch-10000-seed0/extended
unset LD_LIBRARY_PATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="/tmp/unifusion-zhx-iqa-isolated:$PWD:$PWD/experiments/vif_m3fd:$PWD/Metric"
CUDA_VISIBLE_DEVICES="" .venv-unifusion/bin/python "$out/traditional.py" > "$out/classical.log" 2>&1 &
pid=$!
UF_PATCH_IQA=1 CUDA_VISIBLE_DEVICES=6 .venv-unifusion/bin/python "$out/traditional.py" > "$out/noref.log" 2>&1
echo "$?" > "$out/noref.status"
wait "$pid"
echo "$?" > "$out/classical.status"
