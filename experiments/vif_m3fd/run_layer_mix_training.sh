#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
run_dir="$PWD/runs/vif_m3fd/layer-mix-finetune"
mkdir -p "$run_dir"/{fixed,learned} "$PWD/.experiment-tmp"
unset PYTHONPATH LD_LIBRARY_PATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export TMPDIR="$PWD/.experiment-tmp" XDG_CACHE_HOME="$PWD/.experiment-tmp/cache"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/nvidia"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

pids=()
cleanup() {
    for pid in "${pids[@]}"; do
        if kill -0 -- "-$pid" 2>/dev/null; then
            kill -TERM -- "-$pid" 2>/dev/null || true
        fi
    done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

run_training() {
    local devices=$1 name=$2
    shift 2
    CUDA_VISIBLE_DEVICES="$devices" setsid .venv-unifusion/bin/python -m torch.distributed.run \
        --standalone --nproc-per-node=4 experiments/vif_m3fd/compare.py train \
        --variant original --optimization bilevel --output "$run_dir/$name" \
        --init-checkpoint checkpoints/m3fd3690-xattn-bilevel-rec4-in8e-4-out2e-4-r4to1-10k-s0-G.pth \
        --split-manifest experiments/vif_m3fd/splits/m3fd-3690-300.json \
        --rec-depth 4 --steps 2000 --snapshot-steps 250 500 1000 2000 \
        --batch 16 --patch-size 128 --workers 3 --seed 2026 \
        --inner-lr 8e-5 --outer-lr 2e-5 --lr-final-multiplier 1 \
        "$@" >> "$run_dir/$name/train.log" 2>&1 &
    pids+=("$!")
}
run_training 0,1,2,3 fixed
run_training 4,5,6,7 learned --layer-mix --layer-mix-lr 2e-4
printf '%s\n' "${pids[@]}" > "$run_dir/launcher-pids.txt"

wait "${pids[0]}" && fixed_status=0 || fixed_status=$?
wait "${pids[1]}" && learned_status=0 || learned_status=$?
printf 'fixed=%s\nlearned=%s\n' "$fixed_status" "$learned_status" | tee "$run_dir/training-status.txt"
exit "$((fixed_status || learned_status))"
