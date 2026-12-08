#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
run=runs/vif_m3fd/patch-size-128-vs-160-500
unset PYTHONPATH LD_LIBRARY_PATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3
export TMPDIR="$PWD/.experiment-tmp" XDG_CACHE_HOME="$PWD/.experiment-tmp/cache"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/nvidia"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
launch=(.venv-unifusion/bin/python -m torch.distributed.run --standalone --nproc-per-node=4)
checkpoint=checkpoints/m3fd3690-xattn-bilevel-rec4-in8e-4-out2e-4-r4to1-10k-s0-G.pth
split=experiments/vif_m3fd/splits/m3fd-3690-300.json
for size in 128 160; do
    "${launch[@]}" experiments/vif_m3fd/compare.py train --variant original --optimization bilevel \
        --output "$run/patch$size" --init-checkpoint "$checkpoint" --split-manifest "$split" \
        --rec-depth 4 --steps 500 --snapshot-steps 250 500 --batch 16 --patch-size "$size" \
        --workers 3 --seed 2026 --inner-lr 8e-5 --outer-lr 2e-5 --lr-final-multiplier 1 \
        > "$run/patch$size/train.log" 2>&1
done
"${launch[@]}" "$run/evaluate.py" --output "$run" --checkpoint "$checkpoint" \
    --split-manifest "$split" --msrs runs/vif_m3fd/layer-weight-sensitivity > "$run/eval.log" 2>&1
