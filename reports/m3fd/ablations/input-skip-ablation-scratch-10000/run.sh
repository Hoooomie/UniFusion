#!/usr/bin/env bash
set -euo pipefail
out="$(cd "$(dirname "$0")" && pwd -P)"
cd "$out/../../.."
exec 9>"$out/run.lock"
flock -n 9
trap 'rc=$?; printf "exit_code=%s\n" "$rc" >"$out/status.txt"' EXIT
unset LD_LIBRARY_PATH
export PYTHONPATH="$PWD/runs/vif_m3fd/reward-0p01-500/bootstrap"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=4,5,6,7
export TMPDIR="$PWD/.experiment-tmp" XDG_CACHE_HOME="$PWD/.experiment-tmp/cache"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/nvidia"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cmd=(.venv-unifusion/bin/python -m torch.distributed.run --standalone --nproc-per-node=4 experiments/vif_m3fd/compare.py)
args=(--variant original --output "$out" --steps 10000 --batch 16 --patch-size 128
      --seed 0 --workers 3 --rec-depth 4 --optimization bilevel --inner-lr 8e-4
      --split-manifest experiments/vif_m3fd/splits/m3fd-3690-300.json)
printf 'training\n' >"$out/status.txt"
"${cmd[@]}" train "${args[@]}" --no-input-skip >>"$out/train.log" 2>&1
printf 'evaluating\n' >"$out/status.txt"
"${cmd[@]}" test "${args[@]}" >>"$out/test.log" 2>&1
printf 'summarizing\n' >"$out/status.txt"
.venv-unifusion/bin/python "$out/summarize.py" >>"$out/launcher.log" 2>&1
