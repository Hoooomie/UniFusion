#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
out=runs/vif_m3fd/patch160-scratch-10000-seed0/extended
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
trap 'echo "$?" > "$out/detection.status"' EXIT
/usr/bin/python "$out/map.py" > "$out/detection.log" 2>&1
/usr/bin/python "$out/presence-auc.py" >> "$out/detection.log" 2>&1
