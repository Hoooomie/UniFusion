#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out="$PWD/runs/vif_m3fd/reward-0p001-paired-500"
mkdir -p "$out"/{control,reward,cache}
exec 9>"$out/run.lock"
flock -n 9 || exit 2
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="$PWD/runs/vif_m3fd/reward-0p01-500/bootstrap:$PWD/runs/reward-gradient/runtime"
export TMPDIR="$PWD/.experiment-tmp" XDG_CACHE_HOME="$out/cache"
export HF_HOME="$out/cache/huggingface" CUDA_CACHE_PATH="$out/cache/nvidia"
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

arm() {
    local name=$1 devices=$2
    shift 2
    local args=(--variant original --backbone vits16 --rec-depth 4
        --split-manifest experiments/vif_m3fd/splits/m3fd-3690-300.json)
    CUDA_VISIBLE_DEVICES="$devices" .venv-unifusion/bin/python -m torch.distributed.run \
        --standalone --nproc-per-node=4 experiments/vif_m3fd/compare.py train \
        "${args[@]}" --optimization bilevel \
        --init-checkpoint checkpoints/m3fd3690-xattn-bilevel-rec4-in8e-4-out2e-4-r4to1-10k-s0-G.pth \
        --steps 500 --snapshot-steps 250 500 --batch 16 --patch-size 128 --workers 2 --seed 2026 \
        --inner-lr 8e-5 --outer-lr 2e-5 --lr-final-multiplier 1 \
        --output "$out/$name" "$@" >"$out/$name/train.log" 2>&1
    for step in 250 500; do
        mkdir -p "$out/$name/eval-$step"
        CUDA_VISIBLE_DEVICES="$devices" .venv-unifusion/bin/python -m torch.distributed.run \
            --standalone --nproc-per-node=4 experiments/vif_m3fd/compare.py test \
            "${args[@]}" --checkpoint "$out/$name/${step}_G.pth" \
            --output "$out/$name/eval-$step" >"$out/$name/eval-$step/test.log" 2>&1
    done
}
export -f arm
export out
case "${1:-}" in
    --add-0p01)
        mkdir -p "$out/reward-0p01"
        setsid bash -c 'arm reward-0p01 4,5,6,7 --reward-checkpoint runs/reward-gradient/weights/model_best.pt --reward-weight 0.01' &
        pids+=("$!")
        ;;
    "")
        setsid bash -c 'arm control 0,1,2,3' &
        pids+=("$!")
        setsid bash -c 'arm reward 4,5,6,7 --reward-checkpoint runs/reward-gradient/weights/model_best.pt --reward-weight 0.001' &
        pids+=("$!")
        ;;
    *) exit 2 ;;
esac
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
printf 'exit_code=%s\n' "$rc" >"$out/status.txt"
if [[ "$rc" -eq 0 ]]; then
    OPENBLAS_NUM_THREADS=1 python -B experiments/vif_m3fd/report_reward_001_pair.py >"$out/report.log" 2>&1 || rc=$?
    printf 'exit_code=%s\n' "$rc" >"$out/status.txt"
fi
exit "$rc"
