#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
out="$PWD/runs/vif_m3fd/patch160-scratch-10000-seed0"
baseline="$PWD/runs/vif_m3fd/original-inner-lr-10000-seed0/inner-8e-4"
split="$PWD/experiments/vif_m3fd/splits/m3fd-3690-300.json"
echo "$$" > "$out/launcher.pid"
trap 'echo "$?" > "$out/status.txt"' EXIT
unset PYTHONPATH LD_LIBRARY_PATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3
export TMPDIR="$PWD/.experiment-tmp" XDG_CACHE_HOME="$PWD/.experiment-tmp/cache"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/nvidia"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
launch=(.venv-unifusion/bin/python -m torch.distributed.run --standalone --nproc-per-node=4 experiments/vif_m3fd/compare.py)
args=(--variant original --optimization bilevel --output "$out" --split-manifest "$split"
      --rec-depth 4 --steps 10000 --batch 16 --patch-size 160 --workers 3 --seed 0
      --inner-lr 8e-4 --outer-lr 2e-4 --lr-final-multiplier 0.1)
"${launch[@]}" train "${args[@]}" >> "$out/train.log" 2>&1
"${launch[@]}" test "${args[@]}" >> "$out/test.log" 2>&1
.venv-unifusion/bin/python "$out/summarize.py" "$baseline" "$out" "$split" >> "$out/launcher.log" 2>&1
